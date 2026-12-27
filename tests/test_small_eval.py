import json
from dataclasses import asdict

import numpy as np
import pytest
from PIL import Image

from agricl.diagnosis.edge import EdgePredictor, OnnxModel, to_input
from agricl.diagnosis.plant_check import PlantCheck
from agricl.evaluation.small_eval import (
    LookConfig,
    app_answers,
    choose,
    live_system,
    look,
    photo_lists,
    print_report,
    read_rows,
    report,
    scores,
    write_bundle,
)

CLASSES = ["apple rust", "apple scab", "corn smut"]


def row(disease, own, whole=None, dice=0.5, group="val", **kw):
    whole = own if whole is None else whole
    return {
        "name": "x",
        "disease": disease,
        "group": group,
        "copied": False,
        "true_share": 10.0,
        "dice": {"a": dice},
        "marked": {"a": 3.0},
        "severity": {"a": 20.0},
        "own": {"a|b": own},
        "whole": {"b": whole},
        "true": {"b": own},
    } | kw


def test_photo_lists_never_give_test_photos_to_the_short_test():
    samples = [
        {
            "name": f"{sp}{h}{i}",
            "image": "",
            "mask": "m",
            "disease": "d",
            "copied": False,
            "source": "plantseg",
            "split": sp,
            "held": h,
        }
        for sp in ("train", "val", "test")
        for h in (False, True)
        for i in range(5)
    ]
    samples.append(samples[0] | {"source": "plantwild"})
    healthy = {"train": ["t.jpg"], "val": ["v.jpg"], "test": ["e.jpg", "f.jpg"]}
    val, test = photo_lists(samples, healthy)
    assert {s["name"][:8] for s in val} == {"valFalse"} and len(val) == 5
    assert [sum(s["group"] == g for s in test) for g in ("test", "held_out", "healthy")] == [
        5,
        15,
        2,
    ]
    a, b = photo_lists(samples, healthy, short=True)
    assert all(s["name"].startswith("val") or s["name"] == "v.jpg" for s in a + b)
    assert not {s["name"] for s in a} & {s["name"] for s in b}


def test_both_is_the_average_probability():
    r = [row("apple rust", [3.0, 0, 0], [0, 1.0, 0])]
    p = np.exp(scores(r, "a", "b", "both"))[0]
    one = lambda z: np.exp(z) / np.exp(z).sum()
    assert np.allclose(
        p, (one(np.array([3.0, 0, 0])) + one(np.array([0, 1.0, 0]))) / 2
    ) and np.isclose(p.sum(), 1)


def rows_for_choice(dice, right):
    """dice: lesion model -> Dice. right: (disease model, view) -> share of photos that are named right."""
    out = []
    for i in range(200):
        z = lambda ok: [4.0, 0, 0] if ok else [0, 4.0, 0]
        part = lambda k, v: z(i < 200 * right[k, v])
        ks = {k for k, _ in right}
        out.append(
            row("apple rust", None)
            | {
                "dice": dice,
                "own": {f"{a}|{k}": part(k, "own") for a in dice for k in ks},
                "whole": {k: part(k, "whole") for k in ks},
            }
        )
    return out


@pytest.mark.parametrize(
    "dice, lesion",
    [
        (
            {"352_fp32": 0.70, "352_int8": 0.695, "512_fp32": 0.705, "512_int8": 0.70},
            "352_int8",
        ),  # half a point is not worth a slower model
        (
            {"352_fp32": 0.70, "352_int8": 0.695, "512_fp32": 0.72, "512_int8": 0.69},
            "512_fp32",
        ),  # INT8 costs 3 points
    ],
)
def test_choose_the_lesion_model(dice, lesion):
    right = {("224_fp32", "own"): 0.7, ("224_fp32", "whole"): 0.6}
    assert choose(rows_for_choice(dice, right), CLASSES)["lesion"] == lesion


def test_choose_the_disease_model_and_view():
    d = {"352_fp32": 0.7}
    c = choose(
        rows_for_choice(
            d,
            {
                ("224_fp32", "own"): 0.7,
                ("224_fp32", "whole"): 0.7,
                ("320_fp32", "own"): 0.705,
                ("320_fp32", "whole"): 0.9,
            },
        ),
        CLASSES,
    )
    assert (c["disease"], c["view"]) == ("224_fp32", "own")  # equal views: own, as in the live app
    c = choose(
        rows_for_choice(
            d,
            {
                ("224_fp32", "own"): 0.7,
                ("224_fp32", "whole"): 0.7,
                ("320_fp32", "own"): 0.8,
                ("320_fp32", "whole"): 0.9,
            },
        ),
        CLASSES,
    )
    assert (c["disease"], c["view"]) == ("320_fp32", "whole") and 0 < c["unknown_threshold"] <= 1


def test_app_answers_follow_the_rules_of_the_app():
    s = {"lesion": "a", "disease": "b", "view": "own", "temperature": 1.0, "unknown_threshold": 0.6}
    sure = {
        "plant": "apple",
        "confidence": 0.9,
        "top3": [],
        "healthy_probability": 0.1,
        "healthy": False,
    }
    rows = [
        row("apple rust", [5.0, 0, 0], plant=sure),
        row("apple rust", [0.1, 0, 0], plant=sure),
        row("apple rust", [0, 0, 5.0], plant=sure),  # a corn disease on an apple leaf is not shown
        row("apple rust", [5.0, 0, 0], plant=sure | {"healthy": True}),
    ]
    a = app_answers(rows, s, CLASSES)
    assert (
        a[0] == ("disease", "apple rust")
        and [d for _, d in a[1:]] == [None] * 3
        and a[3][0] == "healthy"
    )


@pytest.fixture
def world(tmp_path):
    """Photos whose colour says the disease and whose dark patch is the lesion, and models that read this off."""
    rng, items = np.random.default_rng(0), []
    for g, n in (("test", 6), ("held_out", 3), ("healthy", 3)):
        for i in range(n):
            a = np.full((60, 80, 3), 40, np.uint8)
            a[..., i % 3] = 200
            m = np.zeros((60, 80), np.uint8)
            if g != "healthy":
                y, x = rng.integers(0, 30), rng.integers(0, 50)
                a[y : y + 25, x : x + 25], m[y : y + 25, x : x + 25] = 0, 255
            Image.fromarray(a).save(tmp_path / f"{g}{i}.png")
            Image.fromarray(m).save(tmp_path / f"{g}{i}_m.png")
            items.append(
                {
                    "name": f"{g}{i}",
                    "image": str(tmp_path / f"{g}{i}.png"),
                    "mask": "" if g == "healthy" else str(tmp_path / f"{g}{i}_m.png"),
                    "disease": "" if g == "healthy" else CLASSES[i % 3],
                    "group": g,
                    "copied": g == "test" and i == 0,
                }
            )
    (tmp_path / "photos.json").write_text(json.dumps(items))
    models = {
        "mark": lambda x: np.where(x.max(1, keepdims=True) < -1, 5.0, -5.0),
        "name": lambda x: 3 * x.mean((2, 3)),
        "turned": lambda x: 3 * x.mean((2, 3))[:, [2, 0, 1]],
    }  # the same answers in another order
    return tmp_path, models


def test_look_and_report(world, capsys):
    root, models = world
    calls = []
    plant = lambda img: calls.append(img.size) or PlantCheck(None, 0.2, [], 0.1, False)
    for k in (0, 1):
        look(
            LookConfig(
                str(root / "photos.json"),
                str(root / "out"),
                {"live": ["mark", 64], "new": ["mark", 64]},
                {"live": ["turned", 32, [1, 2, 0]], "new": ["name", 32]},
                [["live", "live"], ["new", "new"]],
                tag="test",
                shard=k,
                shards=2,
            ),
            load=models.get,
            plant=plant,
        )
    rows = read_rows(root / "out", "test")
    assert len(rows) == 12 == len(calls)
    assert all(r["whole"]["live"] == r["whole"]["new"] for r in rows)  # the other order is undone
    s = {"view": "own", "temperature": 1.0, "unknown_threshold": 0.0}
    res = report(rows, {n: s | {"lesion": n, "disease": n} for n in ("live", "new")}, CLASSES)
    n = res["new"]
    assert (
        n["naming"]["test"]["true"]["photos"] == 6
        and n["naming"]["test_no_copies"]["own"]["photos"] == 5
    )
    assert n["dice"]["test"]["mean_dice"] > 0.9 and n["healthy_marked"]["mean_percent"] < 1
    assert n["naming"]["test"]["whole"]["top1"] == 1.0
    for g in n["app"].values():
        assert np.isclose(
            g["right_disease"] + g["wrong_disease"] + g["said_healthy"] + g["no_name"], 1
        )
    assert n["app"]["held_out"]["right_disease"] == 0
    print_report(res)
    assert "right disease" in capsys.readouterr().out
    json.dumps(res)


def test_bundle_can_be_used_by_the_app(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    assert ort
    from pathlib import Path

    live = Path(__file__).resolve().parent.parent / "deploy" / "edge_bundle"
    known = json.loads((live / "classes.json").read_text())
    les, dis, s = live_system(live, sorted(known))
    assert [known[i] for i in dis["live"][2]] == sorted(known)
    models = {"lesion": {"352_int8": les["live"]}, "disease": {"224_fp32": dis["live"]}}
    choice = s | {"lesion": "352_int8", "disease": "224_fp32", "view": "both"}
    b = write_bundle(tmp_path / "b", live, choice, models, known)
    img = Image.open(live.parent / "examples" / "tomato_late_blight.jpg")
    old, new = EdgePredictor(live).diagnose(img), EdgePredictor(b).diagnose(img)
    assert (old.lesion == new.lesion).all() and EdgePredictor(b).view == "both"
    assert json.loads((b / "edge_bundle.json").read_text())["classifier"]["view"] == "both"


def test_the_app_names_a_photo_as_the_comparison_did():
    """The numbers of notebook 15 hold for the app only if both work out the view "both" in the same way."""
    pytest.importorskip("onnxruntime")
    from pathlib import Path
    from agricl.diagnosis.calibration import softmax

    live = Path(__file__).resolve().parent.parent / "deploy" / "edge_bundle"
    known = json.loads((live / "classes.json").read_text())
    les, dis, s = live_system(live, known)
    app, model = EdgePredictor(live), dis["live"][0]
    assert app.view == s["view"] == "both"
    img = Image.open(live.parent / "examples" / "apple_scab.jpg").convert("RGB")
    box = app.diagnose(img).crop_box
    one = lambda part: OnnxModel(model)(to_input(part, 224, Image.BICUBIC)).ravel().tolist()
    row = {"own": {"live|live": one(img.crop(box))}, "whole": {"live": one(img)}}
    want = softmax(scores([row], "live", "live", "both"), s["temperature"])
    assert np.allclose(softmax(app.name_scores(img, box), app.temperature), want, atol=1e-5)


def test_config_survives_the_command_line():
    c = LookConfig("p", "o", {"a": ["f", 1]}, {"b": ["g", 2, [0]]}, [["a", "b"]])
    assert LookConfig(**json.loads(json.dumps(asdict(c)))) == c and c.name == "look_val_0"
