"""Helpers shared by the training scripts."""

from __future__ import annotations

import random

import numpy as np
import torch

from ..data.plantseg import load_records, split_seen_unseen


def seed_all(seed: int) -> None:
    """Same random numbers in every run with the same seed."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_splits(cfg) -> dict:
    """PlantSeg records by part: train, val, test_seen and the held-out diseases (unseen).

    cfg needs data_root, seed and limit (> 0: at most that many random photos per part,
    for a smoke test)."""
    seen, unseen = split_seen_unseen(load_records(cfg.data_root))
    splits = {
        "train": [r for r in seen if r.split == "train"],
        "val": [r for r in seen if r.split == "val"],
        "test_seen": [r for r in seen if r.split == "test"],
        "unseen": unseen,  # every split: these diseases are never trained on
    }
    if cfg.limit:
        rng = random.Random(cfg.seed)
        splits = {k: rng.sample(v, min(len(v), cfg.limit)) for k, v in splits.items()}
    return splits
