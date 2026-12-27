import json

import numpy as np
import pytest
import torch
from PIL import Image

from agricl.data.lesion_dataset import MEAN, STD
from agricl.diagnosis.edge import OnnxModel, to_input
from agricl.evaluation.metrics import dice
from agricl.training.train_small import (
    SHARES,
    LesionPhotos,
    SmallConfig,
    Students,
    disease_loss,
    export,
    lesion_loss,
    lesion_photos,
    marks,
    soft_path,
    train,
)
from test_train_diseases import Colours, data, photo  # noqa: F401  (data is a fixture)


class Dark(torch.nn.Module):
    """A lesion teacher that marks every dark pixel. Or nothing at all."""

    def __init__(self, blind=False):
        super().__init__()
        self.blind = blind

    def forward(self, x):
        rgb = x * torch.tensor(STD, device=x.device).view(1, 3, 1, 1) + torch.tensor(
            MEAN, device=x.device
        ).view(1, 3, 1, 1)
        z = torch.where(rgb.amax(1, keepdim=True) < 62 / 255, 6.0, -6.0)
        return z * 0 - 6 if self.blind else z


@pytest.fixture
def world(data):  # noqa: F811
    root, _, samples = data
    rng, paths = np.random.default_rng(5), []
    for i in range(4):
        photo((40, 200, 40), rng)[0].crop((0, 0, 3, 3)).resize((60, 48)).save(
            root / f"healthy{i}.png"
        )
        paths.append(str(root / f"healthy{i}.png"))
    (root / "healthy.json").write_text(json.dumps({"train": paths, "val": [], "test": []}))
    return root, samples


def config(root, job, **kw):
    base = dict(
        sizes=[16, 32],
        full=32,
        batch_size=8,
        epochs=6,
        draws=64,
        lr=0.05,
        ema=0.9,
        weight_decay=0.0,
        workers=0,
        part_epochs=0,
        check_every=3,
        teacher={"img_size": 48},
    )
    return SmallConfig(
        str(root / "samples.json"),
        str(root / "healthy.json"),
        str(root / "small_out"),
        str(root / "soft"),
        job=job,
        **base | kw,
    )


def test_marks_and_drawing_shares(world):
    root, _ = world
    for k in (0, 1):
        marks(config(root, "marks", shard=k, shards=2), Dark())
    kept, w = lesion_photos(config(root, "lesion"))
    for source, share in SHARES.items():
        assert np.isclose(sum(a for a, s in zip(w, kept) if s["source"] == source), share)
    s = next(s for s in kept if s["source"] == "plantwild")
    soft = Image.open(soft_path(config(root, "lesion"), s))
    assert soft.size == (48, 48) and np.asarray(soft).max() > 250


def test_wild_photos_without_teacher_marks_are_left_out(world):
    root, _ = world
    marks(config(root, "marks"), Dark(blind=True))
    kept, _ = lesion_photos(config(root, "lesion"))
    assert {s["source"] for s in kept} == {"plantseg", "healthy"} and sum(
        s["source"] == "plantseg" for s in kept
    ) == 48


def test_missing_marks_stop_the_training(world):
    root, _ = world
    marks(config(root, "marks", shard=0, shards=2), Dark())
    with pytest.raises(AssertionError, match="no teacher marks"):
        lesion_photos(config(root, "lesion"))


def test_photo_and_both_masks_are_cut_and_turned_together(world):
    root, _ = world
    cfg = config(root, "lesion", full=64, zoom_p=1.0)
    marks(config(root, "marks"), Dark())
    kept, _ = lesion_photos(cfg)
    for (
        s
    ) in (
        kept
    ):  # photo and marks are drawn from the mask itself: JPEG would blur the edges of such small photos
        if s["source"] == "plantseg":
            m = Image.open(s["mask"])
            s["image"] = str(root / (s["name"] + ".png"))
            m.convert("RGB").save(s["image"])
            m.resize((48, 48), Image.BILINEAR).save(soft_path(cfg, s))
    ds = LesionPhotos(kept, cfg)
    ds.jitter = lambda im: im
    torch.manual_seed(0)
    found, soft = [], []
    for i, s in enumerate(kept):
        x, y, t, known = ds[i]
        assert (
            x.shape == (3, 64, 64)
            and y.shape == t.shape == (1, 64, 64)
            and known == (s["source"] != "plantwild")
        )
        seen = x[:1] * STD[0] + MEAN[0] > 0.5
        if s["source"] == "plantseg":
            found.append(dice(seen.numpy(), y.numpy()))
            soft.append(dice(t.numpy() > 0.5, y.numpy()))
        if s["source"] == "healthy":
            assert not y.any() and not t.any()
    assert np.mean(found) > 0.95 and np.mean(soft) > 0.95


def test_losses_reward_the_right_answer():
    cfg = SmallConfig("", "", "", "", own_share=0.0)
    t = torch.randn(4, 5)
    y = torch.eye(5)[:4]
    assert disease_loss([t, t], y, t, cfg).abs() < 1e-5 < disease_loss([t, -t], y, t, cfg)
    true = torch.zeros(3, 1, 16, 16)
    true[:2, :, 4:9, 4:9] = 1  # the third photo is healthy
    good, known = true * 12 - 6, torch.tensor([1.0, 0.0, 1.0])
    small = torch.nn.functional.interpolate(good, size=(8, 8))
    assert (
        lesion_loss([good], true, true, known)
        < lesion_loss([small], true, true, known)
        < lesion_loss([-good], true, true, known)
    )
    assert torch.isfinite(lesion_loss([good], true, true, known * 0))


def students(job, seed=3):
    torch.manual_seed(seed)
    return (
        Students([16, 32], lambda: Colours(2), "bicubic")
        if job == "disease"
        else Students([16, 32], lambda: torch.nn.Conv2d(3, 1, 1), "bilinear")
    )


class Teacher(Colours):
    """Knows the two diseases by their colour: apple scab is red, rice blast is green."""

    def __init__(self):
        super().__init__(2)
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.bias.zero_()
            self.head.weight[0, 0] = self.head.weight[1, 1] = 3.0


@pytest.mark.parametrize("job", ["disease", "lesion"])
def test_training_works_and_parts_equal_one_run(world, job):
    root, _ = world
    marks(config(root, "marks"), Dark())
    teacher = Teacher() if job == "disease" else None
    one = config(root, job, lr=0.05 if job == "disease" else 0.2)
    assert train(one, students(job), teacher)
    h = json.loads((root / "small_out" / f"{job}.json").read_text())["history"]
    assert (
        len(h) == 6
        and h[-1]["loss"] < h[0]["loss"]
        and set(h[-1]["val"]) == {"16", "32"}
        and "val" not in h[0]
    )
    assert min(h[-1]["val"].values()) > (0.8 if job == "disease" else 0.4)
    assert not (root / "small_out" / f"{job}_last.pt").exists()

    two = config(root, job, lr=one.lr, part_epochs=3)
    two.out_dir = str(root / "parts")
    (root / "parts").mkdir()
    (root / "parts" / "marks_0.json").write_bytes(
        (root / "small_out" / "marks_0.json").read_bytes()
    )
    assert not train(two, students(job), teacher) and train(two, students(job, seed=9), teacher)
    for size in (16, 32):
        a, b = (
            torch.load(root / d / f"{job}_{size}.pt", weights_only=True)
            for d in ("small_out", "parts")
        )
        assert all(torch.equal(a[k], b[k]) for k in a)


def test_exported_files_answer_like_the_networks(world):
    for m in ("onnx", "onnxruntime", "timm"):
        pytest.importorskip(m)
    from agricl.models.classifier import MOBILENET_V3, build_classifier
    from agricl.models.linknet import LinkNet18

    root, samples = world
    out = root / "small_out"
    out.mkdir()
    (out / "classes.json").write_text(json.dumps(["apple scab", "rice blast"]))
    nets = {
        "disease": build_classifier(2, MOBILENET_V3, pretrained=False),
        "lesion": LinkNet18(pretrained=False),
    }
    for k, n in nets.items():
        torch.save(n.state_dict(), out / f"{k}_64.pt")
    found = export(
        out,
        {"disease": [64], "lesion": [64]},
        str(root / "samples.json"),
        root / "onnx",
        calibration=4,
    )
    assert set(found["lesion"]) == {"64_fp32", "64_int8"} and set(found["disease"]) == {"64_fp32"}
    x = to_input(Image.open(samples[0]["image"]), 64)
    for k, n in nets.items():
        with torch.no_grad():
            want = n.eval()(torch.from_numpy(x)).numpy()
        assert np.allclose(OnnxModel(found[k]["64_fp32"][0])(x), want, atol=1e-3)
    assert OnnxModel(found["lesion"]["64_int8"][0])(x).shape == (1, 1, 64, 64)
