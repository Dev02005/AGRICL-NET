import csv
import json

import numpy as np
import pytest
import torch
from PIL import Image

from agricl.cl.model import IncrementalNet
from agricl.training.train_tomato import (
    MODELS,
    PHASES,
    TomatoConfig,
    augment,
    fold_indices,
    predict,
    prepare,
    read_list,
    run,
    table,
    ten_parts,
    to_16bit,
)

COLS = ("path", "cls", "source_file", "md5_pixels", "pv_leaf_id", "leaf_group")


class TinyNet(torch.nn.Module):
    """Colour averages, then a linear layer."""

    def __init__(self, n, name=""):
        super().__init__()
        self.head = torch.nn.Linear(12, n)

    def features(self, x):
        return torch.nn.functional.adaptive_avg_pool2d(x, 2).flatten(1)

    def forward(self, x):
        return self.head(self.features(x))


class TinySteps(IncrementalNet):
    def __init__(self, n, name=""):
        torch.nn.Module.__init__(self)
        self.backbone, self.dim = TinyNet(1), 12
        self.backbone.forward = self.backbone.features
        self.head = torch.nn.Linear(12, n, bias=False)


@pytest.fixture
def listing(tmp_path):
    """10 classes, 20 photos each: 8 leaves with two photos, 4 with one. One colour per class."""
    rows, rng = [], np.random.default_rng(0)
    for c in range(10):
        colour = np.array([c % 3, c // 3 % 3, c // 9]) * 100 + 25
        for i in range(20):
            p = f"tomato/train/class{c}/{i}.png"
            (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(
                (colour + rng.integers(-8, 9, (16, 16, 3))).clip(0, 255).astype(np.uint8)
            ).save(tmp_path / p)
            leaf = i // 2 if i < 16 else i
            rows.append(
                dict(
                    path=p,
                    cls=f"class{c}",
                    source_file=f"{i}",
                    md5_pixels=f"{c}-{i}",
                    pv_leaf_id=str(leaf),
                    leaf_group=f"{c}_{leaf}",
                )
            )
    return tmp_path, rows


def save(root, rows):
    with open(root / "list.csv", "w", newline="") as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        w.writerows(rows)
    return root / "list.csv"


def test_read_list_finds_split_leaves_and_missing_photos(listing):
    root, rows = listing
    assert len(read_list(save(root, rows), root)) == 200
    with pytest.raises(AssertionError, match="more than one group"):
        read_list(save(root, [dict(rows[0], leaf_group="other")] + rows[1:]), root)
    with pytest.raises(AssertionError, match="missing"):
        read_list(save(root, rows + [dict(rows[0], path="tomato/none.png")]), root)


def test_folds_cover_everything_once_and_keep_leaves_together():
    rng = np.random.default_rng(1)
    group = np.sort(rng.integers(0, 900, 3000))
    y = group % 10
    for split in ("random", "leaf"):
        seen = []
        for k in range(5):
            tr, va, te = fold_indices(y, group, split, k)
            assert len(tr) + len(va) + len(te) == 3000 and not (
                set(tr) & set(te) or set(tr) & set(va) or set(va) & set(te)
            )
            assert abs(len(te) / 3000 - 0.1) < 0.01 and abs(len(va) / 3000 - 0.1) < 0.01
            assert np.abs(np.bincount(y[te], minlength=10) / np.bincount(y) - 0.1).max() < 0.03
            shared = np.isin(group[te], group[tr]).mean()
            assert shared == 0 if split == "leaf" else shared > 0.5
            seen += [*va, *te]
        assert sorted(seen) == list(range(3000))
    assert (ten_parts(y, group) == ten_parts(y, group)).all()


def test_augment_keeps_shape_and_range():
    torch.manual_seed(0)
    x = torch.rand(6, 3, 32, 32)
    a = augment(x)
    assert a.shape == x.shape and 0 <= a.min() and a.max() <= 1 and not torch.allclose(a, x)
    grey = augment(torch.full((4, 3, 32, 32), 0.5))
    assert grey.std((2, 3)).max() < 0.01  # no black corners after a turn


def test_16bit_size():
    m = TinyNet(10)
    assert to_16bit(m) == pytest.approx((12 * 10 + 10) * 2 / 1e6)
    assert torch.equal(m.head.weight, m.head.weight.half().float())


def test_run_all_models_on_both_kinds_of_folds(listing, tmp_path):
    root, rows = listing
    info = prepare(read_list(save(root, rows), root), tmp_path / "d.npz", size=16, workers=2)
    assert info["photos"] == 200 and info["leaf_groups"] == 120 and len(info["classes"]) == 10
    out = tmp_path / "out"
    base = dict(
        data=str(tmp_path / "d.npz"),
        out_dir=str(out),
        epochs=12,
        swin_epochs=12,
        step_epochs=6,
        batch_size=16,
        lr=0.1,
        swin_lr=0.1,
        memory_per_class=5,
    )
    for split, models in (("random", ("mobilenetv2", "swin", "small")), ("leaf", MODELS)):
        r = run(TomatoConfig(split=split, models=models, **base), build=TinyNet, make=TinySteps)
        assert r["train_photos"] == 160 and r["scored_photos"] == 20
        assert (
            r["models"]["mobilenetv2"]["accuracy"] > 0.8 and r["models"]["small"]["accuracy"] > 0.8
        )
    assert (out / "leaf_0_small.pt").exists() and not (out / "leaf_0_swin.pt").exists()
    dev = run(
        TomatoConfig(split="leaf", dev=True, models=("mobilenetv2",), **base | {"epochs": 1}),
        build=TinyNet,
    )
    assert dev["config"]["dev"]
    t = table(out)
    assert set(t) == {"random", "leaf"} and t["leaf"]["leaf_also_in_training"] == 0
    steps = t["leaf"]["models"]["large_steps"]
    assert len(steps["after_each_phase"]) == len(PHASES) and steps["folds"] == 1
    assert steps["after_each_phase"][-1] == pytest.approx(steps["accuracy"])
    cm = np.array(
        json.loads((out / "leaf_0.json").read_text())["models"]["large_steps"]["confusion"]
    )
    assert cm.sum() == 20 and (cm.sum(1) == 2).all()  # true classes are back in the usual order


def test_teacher_must_come_first(listing, tmp_path):
    root, rows = listing
    prepare(read_list(save(root, rows), root), tmp_path / "d.npz", size=16, workers=2)
    with pytest.raises(AssertionError, match="swin before"):
        run(
            TomatoConfig(
                data=str(tmp_path / "d.npz"),
                out_dir=str(tmp_path / "o"),
                models=("small",),
                epochs=1,
            ),
            build=TinyNet,
        )


@pytest.mark.parametrize("net", ["large", "small"])
def test_real_network_grows(net):
    pytest.importorskip("timm")
    from agricl.training.train_tomato import NETS

    m = IncrementalNet(4, NETS[net], pretrained=False).eval()
    m.expand(2)
    x = torch.randint(0, 255, (2, 3, 64, 64), dtype=torch.uint8)
    assert predict(m, x).shape == (2, 6) and predict(m, x, features=True).shape == (2, m.dim)
