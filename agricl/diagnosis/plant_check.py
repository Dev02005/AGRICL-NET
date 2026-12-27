"""Plant and health check: which plant is in the photo, and does it look healthy? (NumPy only)

The disease classifier only knows diseases, so it calls every photo diseased and
can mix up crops. This small extra model (MobileNetV3, trained in notebook 09 on
whole photos of leaves, fruit and vegetables) answers two questions first:
  1. Which plant is it? One of the 34 PlantSeg plants, or "other".
  2. Is it healthy or diseased?
Its output is one row of len(plants) + 1 logits: the plant logits, then one
"healthy" logit (sigmoid > healthy_threshold means healthy).

How the answer is used (combine()):
  plant not recognised      -> "unsupported_plant": severity shown, no disease name
  healthy                   -> "healthy": no disease name
  diseased                  -> the normal decision, with the disease list
                               limited to that plant's diseases
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from .calibration import softmax
from .decision import Decision, decide

# The 34 PlantSeg plants, lower case (PlantSeg Metadata.csv "Plant" column).
PLANTS = (
    "apple",
    "banana",
    "basil",
    "bean",
    "bell pepper",
    "blueberry",
    "broccoli",
    "cabbage",
    "carrot",
    "cauliflower",
    "celery",
    "cherry",
    "citrus",
    "coffee",
    "corn",
    "cucumber",
    "eggplant",
    "garlic",
    "ginger",
    "grape",
    "lettuce",
    "maple",
    "peach",
    "plum",
    "potato",
    "raspberry",
    "rice",
    "soybean",
    "squash",
    "strawberry",
    "tobacco",
    "tomato",
    "wheat",
    "zucchini",
)
OTHER = "other"  # fruit and vegetables of plants outside the 34
LABELS = PLANTS + (OTHER,)  # plant head order used in training

MESSAGES = {
    "healthy": "No signs of disease: the {plant} looks healthy.",
    "unsupported_plant": "This plant is not one of the 34 plants the system knows, or it could "
    "not be recognised "
    "in this photo. The diseased area is shown, but the disease cannot be named. "
    "Please consult an expert.",
}


def plant_of_disease(disease: str) -> str | None:
    """PlantSeg disease names start with the plant name ("grapevine leafroll disease" -> grape)."""
    d = disease.lower()
    matches = [p for p in PLANTS if d.startswith(p)]
    return max(matches, key=len) if matches else None


def title(plant: str) -> str:
    return plant[:1].upper() + plant[1:]


@dataclass
class PlantCheck:
    plant: str | None  # None: not one of the 34 plants (or not recognised)
    confidence: float  # calibrated probability of the top plant label
    top3: list[tuple[str, float]]
    healthy_probability: float
    healthy: bool


def read_logits(
    logits: np.ndarray,
    labels: tuple[str, ...] | list[str],
    temperature: float,
    plant_threshold: float,
    healthy_threshold: float,
) -> PlantCheck:
    z = np.asarray(logits, np.float32).reshape(-1)
    plant_logits, healthy_logit = z[:-1], float(z[-1])
    if len(plant_logits) != len(labels):
        raise ValueError(f"model gives {len(plant_logits)} plant scores for {len(labels)} labels")
    probs = softmax(plant_logits[None], temperature)[0]
    order = np.argsort(-probs)[:3]
    top3 = [(labels[i], float(probs[i])) for i in order]
    best, conf = top3[0]
    healthy_p = float(1 / (1 + np.exp(-healthy_logit)))
    plant = best if best != OTHER and conf >= plant_threshold else None
    return PlantCheck(plant, conf, top3, healthy_p, healthy_p >= healthy_threshold)


def restrict_to_plant(probs: np.ndarray, class_names: list[str], plant: str) -> np.ndarray:
    """Zero the diseases of other plants. Not renormalised, so the unknown-disease
    threshold still sees the classifier's own confidence."""
    keep = np.array([plant_of_disease(c) == plant for c in class_names])
    if not keep.any():
        return np.asarray(probs, float)
    return np.where(keep, probs, 0.0)


def combine(
    probs: np.ndarray,
    class_names: list[str],
    threshold: float,
    lesion_share: float,
    check: PlantCheck | None,
) -> Decision:
    """The disease decision, informed by the plant and health check (if there is one)."""
    if check is None:
        return decide(probs, class_names, threshold, lesion_share)
    if check.plant is None:
        # The plant check is unsure of the plant. If it does not think the photo is healthy and the disease
        # model is confident about lesions it found, keep that disease: on 90 internet photos (Sample Test 4)
        # this gave back 4 right disease names for 1 more false alarm on a healthy photo.
        if not check.healthy:
            d = decide(probs, class_names, threshold, lesion_share)
            if d.status == "disease":
                return d
        return Decision(
            "unsupported_plant", None, check.confidence, [], MESSAGES["unsupported_plant"]
        )
    if check.healthy:
        return Decision(
            "healthy",
            None,
            check.healthy_probability,
            [],
            MESSAGES["healthy"].format(plant=check.plant),
        )
    d = decide(
        restrict_to_plant(probs, class_names, check.plant), class_names, threshold, lesion_share
    )
    d.top3 = [(n, p) for n, p in d.top3 if p > 0]  # plants with fewer than 3 diseases
    return d


Model = Callable[[np.ndarray], np.ndarray]


class PlantChecker:
    """Runs the plant and health model on the whole photo (squashed to img_size, as in training)."""

    def __init__(
        self,
        model: Model,
        labels: list[str] | tuple[str, ...] = LABELS,
        temperature: float = 1.0,
        plant_threshold: float = 0.0,
        healthy_threshold: float = 0.5,
        img_size: int = 224,
    ) -> None:
        self.model, self.labels = model, tuple(labels)
        self.temperature, self.plant_threshold = temperature, plant_threshold
        self.healthy_threshold, self.img_size = healthy_threshold, img_size

    @classmethod
    def from_bundle(
        cls, bundle_dir: str | Path, section: dict, threads: int | None = None
    ) -> "PlantChecker":
        """section: edge_bundle.json "plant_check" entry {"onnx", "config"}."""
        from .edge import OnnxModel

        d = Path(bundle_dir)
        cfg = json.loads((d / section["config"]).read_text())
        return cls(
            OnnxModel(d / section["onnx"], threads),
            cfg["labels"],
            float(cfg["temperature"]),
            float(cfg["plant_threshold"]),
            float(cfg["healthy_threshold"]),
            int(cfg["img_size"]),
        )

    def __call__(self, img: Image.Image) -> PlantCheck:
        from .edge import to_input

        logits = self.model(to_input(img, self.img_size, Image.BICUBIC))
        return read_logits(
            logits, self.labels, self.temperature, self.plant_threshold, self.healthy_threshold
        )
