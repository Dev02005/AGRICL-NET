"""Compare the new small models with the ones in the live app, exactly as the app runs them (notebook 15).

Everything goes through the ONNX files on the CPU with the app's own functions. No PyTorch is needed here.
  1. look at the validation photos with every candidate, then choose() the input sizes, the precision and what the
     disease model gets to see. No test photo is used for a choice.
  2. look at the test photos with the live models and with the chosen ones, then report() both side by side.

Views of a photo for the disease model:
  own     the crop around the lesions that the system's own lesion model found: what the live app uses
  whole   the whole photo
  both    average of the two
  true    the crop around the true lesions. A user cannot give it; our documents' 71.5% was measured this way
"""

from __future__ import annotations

import json
import random
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from ..diagnosis.calibration import (
    auroc,
    fit_temperature,
    macro_f1,
    softmax,
    threshold_at_tpr,
    topk_accuracy,
)
from ..data.plantseg import open_photo
from ..diagnosis.edge import VIEWS, OnnxModel, average_views, lesion_from_logits, to_input
from ..diagnosis.leaf import vegetation_mask
from .metrics import dice
from ..diagnosis.plant_check import PlantCheck, PlantChecker, combine
from ..diagnosis.roi import roi_box
from ..diagnosis.severity import compute_severity

LARGER_GAIN = 0.01  # the larger, slower input is used only if it is at least 1 point better on validation photos
INT8_LOSS = 0.01  # INT8 is used only if it costs at most 1 point there
SIZE_GROUPS = ((0, 5), (5, 15), (15, 30), (30, 101))  # diseased share of the photo, percent


@dataclass
class LookConfig:
    photos: str  # JSON list of {"name", "image", "mask", "disease", "group", "copied"}
    out_dir: str
    lesion: dict  # name -> [onnx file, input size]
    disease: dict  # name -> [onnx file, input size], and the output position of each disease if its order differs
    pairs: list  # [lesion name, disease name]: whose crops the disease model gets
    plant_bundle: str = ""  # folder with the plant check: also needed for app_answers()
    tag: str = "val"
    threads: int = 2
    shard: int = 0
    shards: int = 1

    @property
    def name(self) -> str:
        return f"look_{self.tag}_{self.shard}"


# ------------------------------------------------------------------ photos
def photo_lists(
    samples: list[dict], healthy: dict[str, list[str]], short: bool = False, seed: int = 0
) -> tuple[list[dict], list[dict]]:
    """(validation, test) photos.

    short: 40 + 40 validation photos in place of both, so the short test sees no test photo."""
    keep = ("name", "image", "mask", "disease", "copied")
    pick = lambda split, held, group: [
        {k: s[k] for k in keep} | {"group": group}
        for s in samples
        if s["source"] == "plantseg"
        and s["held"] == held
        and (split is None or s["split"] == split)
    ]
    empty = lambda paths: [
        {
            "name": Path(p).name,
            "image": p,
            "mask": "",
            "disease": "",
            "copied": False,
            "group": "healthy",
        }
        for p in paths
    ]
    val = pick("val", False, "val")
    if not short:
        return val, pick("test", False, "test") + pick(None, True, "held_out") + empty(
            healthy["test"]
        )
    val = random.Random(seed).sample(val, min(80, len(val)))
    half = len(val) // 2
    return val[:half], [s | {"group": "test"} for s in val[half:]] + pick("val", True, "held_out")[
        :20
    ] + empty(healthy["val"][:20])


# ------------------------------------------------------------------ run the models
def look(cfg: LookConfig, load=None, plant=None) -> list[dict]:
    """One row per photo: Dice and marked share of every lesion model, scores of every disease
    model in every view."""
    load = load or (lambda f: OnnxModel(f, cfg.threads))
    lesion = {k: (load(f), n) for k, (f, n) in cfg.lesion.items()}
    disease = {k: (load(f), n, *order) for k, (f, n, *order) in cfg.disease.items()}
    if plant is None and cfg.plant_bundle:
        b = Path(cfg.plant_bundle)
        plant = PlantChecker.from_bundle(
            b, json.loads((b / "edge_bundle.json").read_text())["plant_check"], cfg.threads
        )

    def name(key: str, part: Image.Image) -> list[float]:
        model, n, *order = disease[key]
        z = np.asarray(model(to_input(part, n, Image.BICUBIC))).ravel()
        return [round(float(v), 4) for v in (z[order[0]] if order else z)]

    todo = json.loads(Path(cfg.photos).read_text())[cfg.shard :: cfg.shards]
    rows, t0 = [], time.time()
    for i, s in enumerate(todo):
        img = open_photo(s["image"])
        rgb = np.array(img)
        true = (
            (np.asarray(Image.open(s["mask"])) > 0).astype(np.uint8)
            if s["mask"]
            else np.zeros(rgb.shape[:2], np.uint8)
        )
        row = {k: s[k] for k in ("name", "disease", "group", "copied")} | {
            "true_share": 100 * float(true.mean()),
            "dice": {},
            "marked": {},
            "severity": {},
        }
        crops = {}
        for k, (model, n) in lesion.items():
            m = lesion_from_logits(np.asarray(model(to_input(img, n))), rgb.shape[:2])
            row["marked"][k] = 100 * float(m.mean())
            if s["mask"]:
                row["dice"][k] = dice(m, true)
            if plant is not None:
                row["severity"][k] = compute_severity(vegetation_mask(rgb, m), m).percent
            crops[k] = img.crop(roi_box(m))
        row["whole"] = {k: name(k, img) for k in disease}
        row["true"] = {k: name(k, img.crop(roi_box(true))) for k in disease} if s["mask"] else {}
        row["own"] = {f"{a}|{b}": name(b, crops[a]) for a, b in cfg.pairs}
        if plant is not None:
            row["plant"] = asdict(plant(img))
        rows.append(row)
        if (i + 1) % 100 == 0:
            print(
                f"{cfg.name}: {i + 1}/{len(todo)} photos, {(time.time() - t0) / (i + 1):.2f} s "
                "each",
                flush=True,
            )
    Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(cfg.out_dir) / f"{cfg.name}.json").write_text(json.dumps(rows))
    return rows


def read_rows(out_dir: str | Path, tag: str) -> list[dict]:
    return [
        r
        for f in sorted(Path(out_dir).glob(f"look_{tag}_*.json"))
        for r in json.loads(f.read_text())
    ]


def scores(rows: list[dict], lesion: str, disease: str, view: str) -> np.ndarray:
    """Scores before softmax. both: the logarithm of the average probability, so a temperature
    works on it as well."""
    own = lambda: np.array([r["own"][f"{lesion}|{disease}"] for r in rows], float)
    whole = lambda: np.array([r["whole"][disease] for r in rows], float)
    if view == "both":
        return average_views(own(), whole())
    return (
        own()
        if view == "own"
        else whole() if view == "whole" else np.array([r["true"][disease] for r in rows], float)
    )


# ------------------------------------------------------------------ choose on validation photos
def choose(rows: list[dict], classes: list[str]) -> dict:
    """The lesion and the disease model, the view, and the two numbers of the unknown-disease
    check."""
    size = lambda k: int(k.split("_")[0])
    val_dice = {k: float(np.mean([r["dice"][k] for r in rows])) for k in rows[0]["dice"]}

    def larger(table: dict[str, float]) -> str:
        best, *rest = sorted((k for k in table if k.endswith("fp32")), key=size)
        for k in rest:
            if table[k] >= table[best] + LARGER_GAIN:
                best = k
        return best

    lesion = larger(val_dice)
    int8 = lesion.replace("fp32", "int8")
    if int8 in val_dice and val_dice[int8] >= val_dice[lesion] - INT8_LOSS:
        lesion = int8
    y = np.array([classes.index(r["disease"]) for r in rows])
    top = {
        k: {v: topk_accuracy(scores(rows, lesion, k, v), y, 1) for v in VIEWS}
        for k in rows[0]["whole"]
    }
    disease = larger({k: v["own"] for k, v in top.items()})
    view = max(VIEWS, key=lambda v: top[disease][v])  # equal: the first one, own
    z = scores(rows, lesion, disease, view)
    t = fit_temperature(z, y)
    return {
        "lesion": lesion,
        "disease": disease,
        "view": view,
        "temperature": t,
        "unknown_threshold": threshold_at_tpr(softmax(z, t).max(1), 0.95),
        "val_dice": val_dice,
        "val_top1": top,
    }


# ------------------------------------------------------------------ compare on test photos
def dice_table(rows: list[dict], lesion: str) -> dict:
    d, t = np.array([r["dice"][lesion] for r in rows]), np.array([r["true_share"] for r in rows])
    sizes = {
        f"{a}-{min(b, 100)}%": float(d[(t >= a) & (t < b)].mean())
        for a, b in SIZE_GROUPS
        if ((t >= a) & (t < b)).any()
    }
    return {"photos": len(rows), "mean_dice": float(d.mean()), "by_lesion_size": sizes}


def app_answers(rows: list[dict], sys_: dict, classes: list[str]) -> list[tuple[str, str | None]]:
    """(status, disease shown) for every photo, with all rules of the app:
    the plant check, the unknown-disease check and the others."""
    p = softmax(scores(rows, sys_["lesion"], sys_["disease"], sys_["view"]), sys_["temperature"])
    out = []
    for r, q in zip(rows, p):
        check = PlantCheck(**r["plant"]) if "plant" in r else None
        d = combine(q, classes, sys_["unknown_threshold"], r["severity"][sys_["lesion"]], check)
        out.append((d.status, d.disease))
    return out


def report(rows: list[dict], systems: dict[str, dict], classes: list[str]) -> dict:
    """systems: name -> {"lesion", "disease", "view", "temperature", "unknown_threshold"}."""
    groups = {g: [r for r in rows if r["group"] == g] for g in ("test", "held_out", "healthy")}
    groups["test_no_copies"] = [r for r in groups["test"] if not r["copied"]]
    res = {}
    for name, s in systems.items():
        o = res[name] = {"naming": {}, "dice": {}, "app": {}}
        for g in ("test", "test_no_copies"):
            if not groups[g]:
                continue
            y = np.array([classes.index(r["disease"]) for r in groups[g]])
            o["naming"][g] = {}
            for v in (*VIEWS, "true"):
                z = scores(groups[g], s["lesion"], s["disease"], v)
                o["naming"][g][v] = {
                    "photos": len(y),
                    "top1": topk_accuracy(z, y, 1),
                    "top3": topk_accuracy(z, y, 3),
                    "macro_f1": macro_f1(z.argmax(1), y, len(classes)),
                }
        for g in ("test", "test_no_copies", "held_out"):
            if groups[g]:
                o["dice"][g] = dice_table(groups[g], s["lesion"])
        if groups["healthy"]:
            m = np.array([r["marked"][s["lesion"]] for r in groups["healthy"]])
            o["healthy_marked"] = {
                "photos": len(m),
                "mean_percent": float(m.mean()),
                "over_5_percent": float((m > 5).mean()),
            }
        conf = {
            g: softmax(
                scores(groups[g], s["lesion"], s["disease"], s["view"]), s["temperature"]
            ).max(1)
            for g in ("test", "held_out")
            if groups[g]
        }
        if len(conf) == 2:
            o["unknown"] = {
                "held_out_flagged": float((conf["held_out"] < s["unknown_threshold"]).mean()),
                "auroc": auroc(conf["test"], conf["held_out"]),
            }
        for g in ("test", "held_out", "healthy"):
            if groups[g] and "plant" in groups[g][0]:
                a = app_answers(groups[g], s, classes)
                right = (
                    np.mean([d == r["disease"] for (_, d), r in zip(a, groups[g])])
                    if g == "test"
                    else 0.0
                )
                named = np.mean([d is not None for _, d in a])
                o["app"][g] = {
                    "photos": len(a),
                    "right_disease": float(right),
                    "wrong_disease": float(named - right),
                    "said_healthy": float(np.mean([st == "healthy" for st, _ in a])),
                    "no_name": float(np.mean([d is None and st != "healthy" for st, d in a])),
                }
    return res


def print_report(res: dict) -> None:
    pc = lambda x: f"{100 * x:6.2f}"
    print("Naming the disease, percent. The live app uses the view own")
    for g in ("test", "test_no_copies"):
        for name, o in res.items():
            for v, s in o["naming"].get(g, {}).items():
                print(
                    f"  {g:14s} {name:5s} {v:6s} photos {s['photos']:5d} | top-1 {pc(s['top1'])} | "
                    f"top-3 {pc(s['top3'])} | macro F1 {pc(s['macro_f1'])}"
                )
    print("Marking the diseased area, mean Dice in percent")
    for g in ("test", "test_no_copies", "held_out"):
        for name, o in res.items():
            if g in o["dice"]:
                s = o["dice"][g]
                print(
                    f"  {g:14s} {name:5s} photos {s['photos']:5d} | {pc(s['mean_dice'])} | by "
                    "diseased share",
                    {k: round(100 * v, 1) for k, v in s["by_lesion_size"].items()},
                )
    for name, o in res.items():
        if "healthy_marked" in o:
            s = o["healthy_marked"]
            print(
                f"  healthy        {name:5s} photos {s['photos']:5d} | wrongly marked on average "
                f"{s['mean_percent']:.2f}% of the photo | more than 5% marked: "
                f"{pc(s['over_5_percent'])}% of photos"
            )
        if "unknown" in o:
            print(
                f"  held_out       {name:5s} called unknown {pc(o['unknown']['held_out_flagged'])} "
                f"| AUROC {o['unknown']['auroc']:.3f}"
            )
    print("What the app would answer, with its plant and health check, percent of photos")
    for g in ("test", "held_out", "healthy"):
        for name, o in res.items():
            if g in o["app"]:
                s = o["app"][g]
                print(
                    f"  {g:14s} {name:5s} photos {s['photos']:5d} | right disease "
                    f"{pc(s['right_disease'])} | wrong disease {pc(s['wrong_disease'])} | "
                    f"healthy {pc(s['said_healthy'])} | no name {pc(s['no_name'])}"
                )


# ------------------------------------------------------------------ the files for the app
def live_system(bundle: str | Path, classes: list[str]) -> tuple[dict, dict, dict]:
    """(lesion models, disease models, settings) of the app's current bundle, for look() and report().
    Its diseases stand in the order they were learned in, so their positions are looked up by name.
    """
    b = Path(bundle)
    c = json.loads((b / "edge_bundle.json").read_text())
    cal = json.loads((b / c["classifier"]["calibration"]).read_text())
    known = json.loads((b / c["classifier"]["classes"]).read_text())
    assert sorted(known) == sorted(classes), "the live app knows other diseases"
    s = {
        "lesion": "live",
        "disease": "live",
        "view": c["classifier"].get("view", "own"),
        "temperature": cal["temperature"],
        "unknown_threshold": cal["unknown_threshold"],
    }
    return (
        {"live": [str(b / c["lesion"]["onnx"]), c["lesion"]["img_size"]]},
        {
            "live": [
                str(b / c["classifier"]["onnx"]),
                c["classifier"]["img_size"],
                [known.index(n) for n in classes],
            ]
        },
        s,
    )


def write_bundle(
    out: str | Path, live: str | Path, choice: dict, models: dict[str, dict], classes: list[str]
) -> Path:
    """A folder the app can use: the chosen models and the live plant check. "view" says what the disease model must
    see; EdgePredictor reads it."""
    out, live = Path(out), Path(live)
    out.mkdir(parents=True, exist_ok=True)
    cfg = {"plant_check": json.loads((live / "edge_bundle.json").read_text())["plant_check"]}
    for f in cfg["plant_check"].values():
        shutil.copy(live / f, out / f)
    for part, key in (("lesion", "lesion"), ("classifier", "disease")):
        file, size = models[key][choice[key]][:2]
        target = f"{part}_{choice[key].split('_')[1]}.onnx"
        shutil.copy(file, out / target)
        cfg[part] = {"onnx": target, "img_size": size}
    cfg["classifier"] |= {
        "classes": "classes.json",
        "calibration": "calibration.json",
        "view": choice["view"],
    }
    (out / "classes.json").write_text(json.dumps(classes, indent=1))
    (out / "calibration.json").write_text(
        json.dumps({k: choice[k] for k in ("temperature", "unknown_threshold")}, indent=2)
    )
    (out / "edge_bundle.json").write_text(json.dumps(cfg, indent=2))
    return out


if __name__ == "__main__":
    look(LookConfig(**json.loads(sys.argv[1])))
