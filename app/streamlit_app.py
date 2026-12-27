"""AgriCL-Net web app: leaf photo -> disease, severity, affected area and advice.

Run:  streamlit run app/streamlit_app.py
Models come from a bundle folder: a full bundle (notebook 05) or an edge
bundle (notebook 06). Without one the app runs in DEMO mode, which only
previews the interface and is not a diagnosis.
Environment: AGRICL_BUNDLE (bundle folder), AGRICL_DEMO=1 (force demo),
AGRICL_SAVE_UNKNOWN=0/1 (store photos the system cannot identify; off by
default for the public demo bundle in deploy/edge_bundle).
Icons are Google Material Symbols (built into Streamlit); no emojis.
Layout works from phone width up: columns stack below 640 px.
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
import random
import sys
import time
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def drop_stale_agricl() -> None:
    """Streamlit reloads only files under app/. After a git pull (the hosted demo updates on every push),
    forget the old agricl modules and cached models so the new code is used without a restart."""
    loaded = sys.modules.get("agricl")
    if loaded is None:
        return
    newest = max(p.stat().st_mtime for p in (ROOT / "agricl").rglob("*.py"))
    if newest > getattr(loaded, "_loaded_at", 0.0):
        for name in [n for n in sys.modules if n == "agricl" or n.startswith("agricl.")]:
            del sys.modules[name]
        st.cache_resource.clear()


drop_stale_agricl()
import agricl  # noqa: E402
from agricl.diagnosis.demo import DemoPredictor  # noqa: E402
from agricl.diagnosis.plant_check import (
    PLANTS,
    plant_of_disease,
    title as plant_title,
)  # noqa: E402

if not hasattr(agricl, "_loaded_at"):
    agricl._loaded_at = time.time()

DEPLOY_BUNDLE = ROOT / "deploy" / "edge_bundle"  # committed edge models for the hosted demo
BUNDLES = [ROOT / "models" / "bundle", ROOT / "models" / "edge_bundle", DEPLOY_BUNDLE]
DEFAULT_BUNDLE = next((b for b in BUNDLES if b.is_dir()), BUNDLES[0])
PLANTSEG = ROOT / "data" / "plantseg"
DEPLOY_EXAMPLES = ROOT / "deploy" / "examples"
UNSEEN_EXAMPLES = {"apple_rust", "wheat_stripe_rust"}  # held out of all training
UNKNOWN_DIR = ROOT / "unknown_images"

# decision status -> (alert kind, icon, title)
STATUS = {
    "disease": ("error", ":material/report:", "Disease identified"),
    "unknown": ("warning", ":material/help:", "Unknown disease"),
    "uncertain": ("info", ":material/question_mark:", "Uncertain result"),
    "no_disease": ("success", ":material/check_circle:", "No diseased area found"),
    "healthy": ("success", ":material/eco:", "Healthy"),
    "unsupported_plant": ("warning", ":material/help:", "Plant not supported"),
}
LEVEL_COLOUR = {"Mild": "green", "Moderate": "orange", "Severe": "red", "No leaf": "gray"}
SOURCES = {
    "Upload": ":material/upload: Upload",
    "Camera": ":material/photo_camera: Camera",
    "Example": ":material/photo_library: Example",
}

st.set_page_config(
    page_title="AgriCL-Net", page_icon=":material/eco:", layout="wide", initial_sidebar_state="auto"
)

# Phone-friendly spacing and type; hide the animated "running" figure (the
# spinner below shows progress instead).
st.markdown(
    """
<style>
[data-testid="stStatusWidget"] { visibility: hidden; }
img { max-width: 100%; height: auto; }
/* Result boxes (Severity, Healthy area, Level): when the boxes get narrow (sidebar open on a small
   screen), shrink the value to fit its box and let the label wrap, instead of cutting them to "Mode...". */
[data-testid="stMetric"] { container-type: inline-size; height: 100%; }
[data-testid="stElementContainer"]:has(> [data-testid="stMetric"]) { flex: 1 1 auto; }  /* same height boxes */
[data-testid="stMetricValue"] { font-size: clamp(1.05rem, 17cqi, 2.25rem); }
[data-testid="stMetricValue"] *, [data-testid="stMetricLabel"] * { overflow: visible !important;
  text-overflow: clip !important; }
[data-testid="stMetricLabel"] * { white-space: normal !important; word-break: normal !important;
  overflow-wrap: normal !important; }
@container (max-width: 150px) { [data-testid="stMetricLabel"] span:has([data-testid="stMetricIcon"]) { display: none; } }
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"], .block-container { padding: 1rem 0.75rem 3rem 0.75rem; }
  h1 { font-size: 1.6rem !important; }
  h3 { font-size: 1.15rem !important; }
  [data-testid="stMetricValue"] { font-size: 1.5rem; }
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading models (first time only)...")
def load_predictor(bundle: str, leaf_method: str):
    from agricl.diagnosis.predictor import AgriCLPredictor

    return AgriCLPredictor(bundle, leaf_method=leaf_method)


@st.cache_resource(show_spinner="Loading edge models (first time only)...")
def load_edge_predictor(bundle: str):
    from agricl.diagnosis.edge import EdgePredictor

    return EdgePredictor(bundle)


def get_predictor(bundle: str, leaf_method: str):
    """(predictor, problem). A full bundle (notebook 05) or an edge bundle
    (notebook 06); otherwise the demo predictor, with the reason."""
    if os.environ.get("AGRICL_DEMO") == "1":
        return DemoPredictor(), "Demo mode was requested (AGRICL_DEMO=1)."
    b = Path(bundle)
    try:
        if (b / "agricl_bundle.json").exists():
            return load_predictor(bundle, leaf_method), None
        if (b / "edge_bundle.json").exists():
            return load_edge_predictor(bundle), None
    except Exception as e:  # missing packages, wrong files: show why and keep the app usable
        return DemoPredictor(), f"The model bundle could not be loaded: {e}"
    return DemoPredictor(), f"No model bundle found in {bundle}."


@st.cache_data
def example_paths(n: int = 12) -> list[str]:
    """A few PlantSeg test photos: from the dataset if it is on this machine,
    else the small set shipped in deploy/examples."""
    test = PLANTSEG / "images" / "test"
    if test.exists():
        files = sorted(test.glob("*.jpg"))
        return [str(p) for p in random.Random(0).sample(files, min(n, len(files)))]
    return [str(p) for p in sorted(DEPLOY_EXAMPLES.glob("*.jpg"))]


def example_name(path: str) -> str:
    stem = Path(path).stem
    if Path(path).parent != DEPLOY_EXAMPLES:
        return stem
    name = stem.replace("_", " ").capitalize()
    return f"{name} (unseen disease)" if stem in UNSEEN_EXAMPLES else name


def bundle_choices() -> list[str]:
    """Folders a visitor may pick. A full bundle contains program code (SAM2-UNet),
    so the path must never be free text: only AGRICL_BUNDLE and the project's own folders."""
    env = os.environ.get("AGRICL_BUNDLE")
    found = ([env] if env else []) + [str(b) for b in BUNDLES if b.is_dir()]
    return list(dict.fromkeys(found)) or [str(DEFAULT_BUNDLE)]


def save_unknown_enabled(bundle: str) -> bool:
    """Photos are stored only on a private install: off for the public demo bundle
    unless AGRICL_SAVE_UNKNOWN=1, and off anywhere with AGRICL_SAVE_UNKNOWN=0."""
    env = os.environ.get("AGRICL_SAVE_UNKNOWN")
    if env is not None:
        return env == "1"
    return Path(bundle).resolve() != DEPLOY_BUNDLE.resolve()


def save_unknown(data: bytes) -> Path:
    """Store an image the system could not identify, for the next learning round.
    Named by content hash, so reruns of the same photo do not create copies."""
    UNKNOWN_DIR.mkdir(exist_ok=True)
    path = UNKNOWN_DIR / f"{hashlib.sha256(data).hexdigest()[:16]}.jpg"
    if not path.exists():
        path.write_bytes(data)
    return path


def app_version() -> str:
    """Short git commit of the running code, so the live demo shows which version it runs."""
    git = ROOT / ".git"
    try:
        head = (git / "HEAD").read_text().strip()
        if not head.startswith("ref: "):
            return head[:7]
        ref = head[5:]
        if (git / ref).is_file():
            return (git / ref).read_text().strip()[:7]
        for line in (git / "packed-refs").read_text().splitlines():
            if line.endswith(" " + ref):
                return line[:7]
    except OSError:
        pass
    return ""


def alert(kind: str, text: str, icon: str) -> None:
    getattr(st, kind)(text, icon=icon)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("AgriCL-Net", icon=":material/eco:")
    st.caption("Plant disease diagnosis with severity estimation and continual learning.")
    choices = bundle_choices()
    bundle = st.selectbox("Model bundle folder", choices)
    if bundle not in choices:  # never trust a value sent by the browser
        bundle = choices[0]
    leaf_method = st.radio(
        "Leaf segmentation",
        ["sam2", "exg"],
        format_func=lambda m: {"sam2": "SAM2 (accurate)", "exg": "Colour index (fast, offline)"}[m],
    )
    explain = st.toggle("Show what the classifier looked at", value=True)
    st.caption(
        "Models trained on PlantSeg (CC BY-NC 4.0): for research and education, not commercial use. "
        "Advice is general guidance; confirm with a local agricultural expert."
    )
    if version := app_version():
        st.caption(f"Version {version}")

predictor, problem = get_predictor(bundle, leaf_method)
store_unknown = save_unknown_enabled(bundle)
checks_plant = (
    getattr(predictor, "plant_checker", None) is not None
)  # bundle trained by notebook 09
if type(predictor).__name__ == "EdgePredictor":
    st.sidebar.info(
        "Edge models (offline): colour-index leaf mask, no heatmap.", icon=":material/wifi_off:"
    )

# ------------------------------------------------------------------- input
st.title(":material/eco: Plant disease diagnosis")
if checks_plant:  # only promise what this bundle can actually do
    st.write(
        "Upload or take a photo of a leaf, fruit or vegetable. AgriCL-Net recognises the plant, checks whether "
        "it is healthy, finds the diseased area, estimates how severe it is, names the disease and suggests "
        "what to do."
    )
else:
    st.write(
        "Upload or take a photo of a diseased leaf or fruit. AgriCL-Net finds the diseased area, estimates how "
        "severe it is, names the disease and suggests what to do."
    )
    st.caption(
        "This version has not learned what a healthy plant looks like, so it names a disease for every photo. "
        "Give it a plant that shows symptoms."
    )
if problem:
    st.warning(
        f"**Demo mode: not a real diagnosis.** {problem} The disease names are placeholders and the "
        "diseased area is guessed from colour. Create a model bundle with notebook 05 or 06 to use the "
        "trained models.",
        icon=":material/science:",
    )

source = st.segmented_control(
    "Photo source", list(SOURCES), default="Upload", format_func=SOURCES.get
)
data = None
if source == "Upload":
    f = st.file_uploader("Plant photo", type=["jpg", "jpeg", "png", "webp"])
    data = f.getvalue() if f else None
elif source == "Camera":
    f = st.camera_input("Take a photo of the leaf or fruit")
    data = f.getvalue() if f else None
else:
    paths = example_paths()
    if not paths:
        st.info("Examples need the PlantSeg dataset in data/plantseg.", icon=":material/info:")
    else:
        choice = st.selectbox("Example photo (PlantSeg test set)", paths, format_func=example_name)
        data = Path(choice).read_bytes()
        if Path(choice).parent == DEPLOY_EXAMPLES:
            st.caption("Photo from the PlantSeg dataset (Wei et al., CC BY-NC 4.0), resized.")

if not data:
    st.info("Add a photo to start.", icon=":material/photo_camera:")
    if not store_unknown:
        st.caption("Photos are analysed in memory and not stored.")
    st.stop()

try:  # convert() reads the whole file, so damaged and fake images fail here, not later
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
except Exception:  # not an image, damaged, or too large to open safely
    st.error(
        "This file could not be opened as a photo. Please upload a JPG or PNG picture of a leaf.",
        icon=":material/broken_image:",
    )
    st.stop()
try:
    with st.spinner("Analysing the photo..."):
        d = predictor.diagnose(img, explain=explain)
except Exception:
    logging.exception("diagnosis failed")  # full details go to the server log only
    st.error(
        "Something went wrong while analysing this photo. Please try another photo.",
        icon=":material/error:",
    )
    st.stop()

# ----------------------------------------------------------------- results
for issue in d.quality.issues:
    st.warning(issue, icon=":material/photo_camera:")

kind, icon, title = STATUS[d.decision.status]
same = d.decision.message.rstrip(".") == title
alert(kind, f"**{title}.**" if same else f"**{title}.** {d.decision.message}", icon)
if d.decision.status == "unknown" and not d.demo:
    if store_unknown:
        st.caption(f"Saved for the next learning round: {save_unknown(data).name}")
    else:
        st.caption(
            "On a private install this photo would be saved for the next learning round; "
            "this public demo does not store photos."
        )

if d.plant is not None:
    if d.plant.plant:
        st.subheader(f"Plant: {plant_title(d.plant.plant)}", icon=":material/potted_plant:")
        st.caption(
            f"{d.plant.confidence * 100:.0f}% sure of the plant. "
            f"Chance it is healthy: {d.plant.healthy_probability * 100:.0f}%."
        )
    elif d.decision.disease and plant_of_disease(d.decision.disease):
        # the plant check was unsure, but the disease model found a confident disease: name its plant
        st.subheader(
            f"Plant: {plant_title(plant_of_disease(d.decision.disease))}",
            icon=":material/potted_plant:",
        )
        st.caption(
            f"Taken from the disease found; the plant check was only {d.plant.confidence * 100:.0f}% sure "
            f"of the plant. Chance it is healthy: {d.plant.healthy_probability * 100:.0f}%."
        )
    else:
        st.subheader("Plant: not recognised", icon=":material/potted_plant:")
        st.caption("Supported plants: " + ", ".join(PLANTS) + ".")

if d.decision.status == "healthy":
    photo, _ = st.columns(2)
    photo.image(d.image, caption="Your photo", width="stretch")
    st.subheader("What to do", icon=":material/tips_and_updates:")
    st.markdown("\n".join(f"- {s}" for s in d.advice.steps))
    st.caption(d.advice.disclaimer)
    st.stop()

left, right = st.columns(2)
left.image(d.image, caption="Your photo", width="stretch")
right.image(
    d.overlay,
    caption="Green: leaf. Red: diseased area. Yellow boxes: affected regions.",
    width="stretch",
)

st.subheader(f"Disease: {d.decision.disease or 'not identified'}", icon=":material/biotech:")
healthy_area = max(
    0.0, 100.0 - d.severity.percent
)  # the rest of the leaf, so the two add up to 100%
c1, c2, c3 = st.columns([1, 1, 1.3])  # wider Level box so "Moderate" is not cut off
c1.metric(
    "Severity",
    f"{d.severity.percent:.1f}%",
    help="Diseased area as a share of the leaf area",
    icon=":material/monitoring:",
    border=True,
)
c2.metric(
    "Healthy area",
    f"{healthy_area:.1f}%",
    help="Leaf area with no disease found (100% minus severity)",
    icon=":material/eco:",
    border=True,
)
c3.metric(
    "Level",
    d.severity.level,
    help="Mild below 20%, Moderate 20-50%, Severe above 50%",
    icon=":material/health_and_safety:",
    border=True,
)
st.progress(
    min(d.severity.percent / 100, 1.0),
    text=f":{LEVEL_COLOUR.get(d.severity.level, 'gray')}[{d.severity.level}] - "
    f"{d.severity.percent:.1f}% of the leaf is diseased, in {len(d.boxes)} affected regions",
)

info, cam = st.columns(2)
with info:
    if d.decision.top3:
        plant_name = d.plant.plant if d.plant is not None else None
        title_text = f"Most likely {plant_name} diseases" if plant_name else "Most likely diseases"
        st.subheader(title_text, icon=":material/query_stats:")
        for name, p in d.decision.top3:
            st.progress(min(max(p, 0.0), 1.0), text=f"{name}: {p * 100:.0f}%")
with cam:
    if d.cam_overlay is not None:
        st.subheader("What the classifier looked at", icon=":material/visibility:")
        st.image(d.cam_overlay, caption="Red: regions that drove the prediction", width="stretch")

st.subheader("What to do", icon=":material/tips_and_updates:")
st.write(f"Type: {d.advice.type_name}.")
st.markdown("\n".join(f"- {s}" for s in d.advice.steps))
if d.advice.severity_note:
    st.info(d.advice.severity_note, icon=":material/medical_services:")
st.caption(d.advice.disclaimer)

with st.expander("Details", icon=":material/list_alt:"):
    st.json(
        {
            "severity_percent": round(d.severity.percent, 2),
            "healthy_area_percent": round(healthy_area, 2),
            "leaf_pixels": d.severity.leaf_pixels,
            "lesion_pixels": d.severity.lesion_pixels,
            "classifier_crop": d.crop_box,
            "confidence": round(d.decision.confidence, 3),
            "photo_sharpness": round(d.quality.sharpness, 1),
            "photo_brightness": round(d.quality.brightness, 1),
            "plant_guesses": (
                [(n, round(p, 3)) for n, p in d.plant.top3] if d.plant is not None else None
            ),
            "healthy_probability": (
                round(d.plant.healthy_probability, 3) if d.plant is not None else None
            ),
            "seconds": {k: round(v, 2) for k, v in d.timings.items()},
        }
    )
