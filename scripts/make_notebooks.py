"""Generate the Colab notebooks in notebooks/ (edit this file, not the .ipynb).

Usage: python scripts/make_notebooks.py
"""

import json
from pathlib import Path

REPO_URL = "https://github.com/Dev02005/AGRICL-NET.git"
SAM2UNET_COMMIT = "01598e5e9912ffb23f965ecbebf4d1dfecbaa56e"  # WZH0120/SAM2-UNet main, 2026-01-16
ROOT = Path(__file__).resolve().parent.parent


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def write(name, cells):
    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    out = ROOT / "notebooks" / name
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("wrote", out)


# ---------------------------------------------------------------- shared setup
BASE_SETUP = [
    md("## GPU check"),
    code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
"""),
    md("""
## Storage and project code from GitHub

Works on **Colab** and **Kaggle**:
* Colab: everything is kept in Google Drive, `MyDrive/Colab Notebooks/agricl-net`.
* Kaggle: turn on *Settings > Accelerator > GPU T4* and *Settings > Internet*. Results go to
  `/kaggle/working/agricl-net` and are kept when you *Save Version*. Downloads go to `/tmp` (fetched again each
  session). To use an earlier notebook's results (or resume a run), attach that notebook's output with
  *Add Input > Notebook Output*: it is copied in automatically below.
"""),
    code(f"""
import os, sys, glob, shutil
ON_KAGGLE = os.path.exists('/kaggle/working')
if ON_KAGGLE:
    WORK = '/tmp'                               # scratch space: code, unzipped data
    DRIVE = '/kaggle/working/agricl-net'        # results, saved with each notebook version
    CACHE = '/tmp/agricl-cache'                 # dataset zip and SAM2 checkpoint
    for src in glob.glob('/kaggle/input/**/agricl-net/runs/*', recursive=True):
        dst = f'{{DRIVE}}/runs/{{os.path.basename(src)}}'
        if os.path.isdir(src) and not os.path.exists(dst):
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns(*globals().get('SKIP_FILES', ())))
            print('copied earlier results:', os.path.basename(src))
else:
    from google.colab import drive
    drive.mount('/content/drive')
    WORK = '/content'
    DRIVE = '/content/drive/MyDrive/Colab Notebooks/agricl-net'   # dataset zip, SAM2 checkpoint and all results
    CACHE = f'{{DRIVE}}/cache'
os.makedirs(CACHE, exist_ok=True)
os.makedirs(f'{{DRIVE}}/runs', exist_ok=True)

CODE = f'{{WORK}}/AGRICL-NET'
if os.path.exists(CODE):
    !git -C {{CODE}} pull -q
else:
    !git clone -q {REPO_URL} {{CODE}}
sys.path.insert(0, CODE)
!git -C {{CODE}} log -1 --format='code version: %h %s'
"""),
    md("## PlantSeg v7 dataset (1.1 GB; on Colab downloaded to Drive once)"),
    code("""
import hashlib
ZIP = f'{CACHE}/plantseg.zip'
if not os.path.exists(ZIP):
    !wget -q --show-progress -O "{ZIP}" "https://zenodo.org/records/17719108/files/plantseg.zip?download=1"

h = hashlib.md5()
with open(ZIP, 'rb') as f:
    for chunk in iter(lambda: f.read(1 << 24), b''):
        h.update(chunk)
assert h.hexdigest() == '9358a66dff88cdd15c4fe009763c40a3', f'bad download, md5 {h.hexdigest()}: delete {ZIP} and rerun'

DATA = f'{WORK}/data/plantseg'
if not os.path.exists(f'{DATA}/Metadata.csv'):
    !unzip -q "{ZIP}" -d "{WORK}/data"
"""),
]
SAM2_SETUP = [
    md("## SAM2-UNet code and SAM2 checkpoint"),
    code(f"""
!pip -q install hydra-core==1.3.2
SAM2UNET = f'{{WORK}}/SAM2-UNet'
if not os.path.exists(SAM2UNET):
    !git clone -q https://github.com/WZH0120/SAM2-UNet.git {{SAM2UNET}}
    !git -C {{SAM2UNET}} checkout -q {SAM2UNET_COMMIT}

from agricl.models.sam2unet import CHECKPOINTS, CHECKPOINT_URL
CKPT = f'{{CACHE}}/{{CHECKPOINTS[SIZE]}}'
if not os.path.exists(CKPT):
    !wget -q --show-progress -O "{{CKPT}}" "{{CHECKPOINT_URL}}{{CHECKPOINTS[SIZE]}}"
print(CKPT, os.path.getsize(CKPT) // 2**20, 'MB')
"""),
]
SETUP = BASE_SETUP + SAM2_SETUP

# ------------------------------------------------- 01: lesion segmentation
write("01_lesion_segmentation.ipynb", [
    md("""
# AgriCL-Net, step 1: lesion segmentation (SAM2-UNet on PlantSeg)

Trains a binary **lesion vs. background** model. All PlantSeg diseases share one "lesion" class, so the model
also works on diseases it has never seen. Three diseases (soybean bacterial blight, wheat stripe rust,
apple rust) are **held out of training** and evaluated separately: that is the project's key experiment.

**Before you start:** Runtime > Change runtime type > **T4 GPU**. The project code is cloned from GitHub;
nothing needs uploading. Run the cells in order. The first run is a **smoke test** (40 images, 1 epoch).
When it finishes without errors, set `SMOKE_TEST = False` and choose Runtime > Run all.

Everything slow (dataset zip, SAM2 checkpoint, training checkpoints) is saved to Google Drive, so a
disconnect only loses the current epoch: run all cells again and training resumes.
"""),
    md("## Settings"),
    code("""
SIZE = 'l'          # Hiera backbone: 't' (fastest), 's', 'b+', 'l' (most accurate, the SAM2-UNet default)
IMG_SIZE = 352      # SAM2-UNet default; must be a multiple of 32
BATCH = 4           # lower to 2 if the model check reports out-of-memory
EPOCHS = 20         # SAM2-UNet default
SMOKE_TEST = True   # True: 40 images, 1 epoch. Set False for the real run.
"""),
    *SETUP,
    code("""
RUN = f"lesion_sam2unet_{SIZE.replace('+', 'p')}_{IMG_SIZE}" + ('_smoke' if SMOKE_TEST else '')
OUT = f'{DRIVE}/runs/{RUN}'
print('results ->', OUT)
"""),
    md("## Model check: one training step on random data (shapes and GPU memory)"),
    code("""
import torch
from agricl.models.sam2unet import LesionSAM2UNet, structure_loss

m = LesionSAM2UNet(SAM2UNET, SIZE, CKPT).cuda().train()
x = torch.randn(BATCH, 3, IMG_SIZE, IMG_SIZE, device='cuda')
y = (torch.rand(BATCH, 1, IMG_SIZE, IMG_SIZE, device='cuda') > 0.8).float()
with torch.autocast('cuda', dtype=torch.float16):
    outs = m(x)
loss = sum(structure_loss(o.float(), y) for o in outs)
loss.backward()
print('outputs:', [tuple(o.shape) for o in outs], 'loss:', round(loss.item(), 4))
print(f'peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB')
del m, x, y, outs, loss
torch.cuda.empty_cache()
"""),
    md("## Train (resumes automatically from Drive)"),
    code("""
from agricl.train_lesion import TrainConfig, train, final_report

cfg = TrainConfig(
    data_root=DATA, out_dir=OUT, repo_dir=SAM2UNET,
    size=SIZE, checkpoint=CKPT, img_size=IMG_SIZE, batch_size=BATCH,
    epochs=1 if SMOKE_TEST else EPOCHS, limit=40 if SMOKE_TEST else 0, workers=2,
)
model = train(cfg)
"""),
    md("""
## Final evaluation at full resolution

* `test_seen`: PlantSeg test images of the diseases used in training.
* `unseen`: all images of the three held-out diseases. If these scores are close to `test_seen`,
  the lesion model works on diseases it has never seen.
* `share_r2` / `share_rmse`: predicted vs. true lesion share of the whole image.
"""),
    code("""
results = final_report(cfg, model)
"""),
    md("## Training curve and example predictions"),
    code("""
import json, matplotlib.pyplot as plt, numpy as np
from agricl.data.plantseg import load_image, load_lesion_mask
from agricl.train_lesion import build_splits, predict_mask

hist = json.load(open(f'{OUT}/history.json'))
ep = [h['epoch'] for h in hist]
fig, ax = plt.subplots(1, 2, figsize=(10, 3))
ax[0].plot(ep, [h['train_loss'] for h in hist]); ax[0].set_title('train loss'); ax[0].set_xlabel('epoch')
ax[1].plot(ep, [h['val_mean_dice'] for h in hist]); ax[1].set_title('val mean Dice'); ax[1].set_xlabel('epoch')
plt.show()

samples = build_splits(cfg)['unseen'][:4]
fig, ax = plt.subplots(len(samples), 3, figsize=(9, 3 * len(samples)))
for row, r in zip(np.atleast_2d(ax), samples):
    img = load_image(r)
    row[0].imshow(img); row[0].set_title(r.disease)
    row[1].imshow(load_lesion_mask(r), cmap='gray'); row[1].set_title('true lesion')
    row[2].imshow(predict_mask(model, img, IMG_SIZE, 'cuda'), cmap='gray'); row[2].set_title('predicted')
    for a in row: a.axis('off')
plt.tight_layout(); plt.show()
"""),
    md("""
## Next
* Smoke test passed? Set `SMOKE_TEST = False` in the settings cell and run all cells.
* Results: `MyDrive/Colab Notebooks/agricl-net/runs/<run name>/` (`best.pt`, `history.json`, `results.json`, per-image CSVs).
* If one epoch takes too long for a Colab session, try `SIZE = 'b+'` or `'s'` and compare the scores.
* When the full run is done, open `02_leaf_and_severity.ipynb`.
"""),
])

# ------------------------------------------------- 02: leaf masks + severity
write("02_leaf_and_severity.ipynb", [
    md("""
# AgriCL-Net, step 2: leaf masks and severity

Uses the trained lesion model from notebook 01 plus **SAM2 (pretrained, no training)** to find the leaf, then
computes severity = lesion pixels / leaf pixels.

**What this measures.** For every image, the same leaf mask is combined once with the *true* lesion mask and
once with the *predicted* one. The gap between the two severities is the lesion model's effect on severity.
It is reported separately for **seen** diseases (PlantSeg test split) and the three **unseen** diseases.
Similar scores for both groups support the project's claim. (True severity, with a true leaf mask, needs the
PDSNets dataset: a later step.)

**Needs:** a finished run of notebook 01 (`best.pt` on Drive) and a T4 GPU.
"""),
    md("## Settings"),
    code("""
SIZE = 'l'            # must match the lesion run from notebook 01
IMG_SIZE = 352        # must match the lesion run from notebook 01
LESION_RUN = f"lesion_sam2unet_{SIZE.replace('+', 'p')}_{IMG_SIZE}"   # folder in MyDrive/Colab Notebooks/agricl-net/runs
N_PER_GROUP = 150     # images per group (seen / unseen); None = all
USE_SAM2_LEAF = True  # False: colour-index (ExG) leaf mask, the offline fallback
"""),
    *SETUP,
    md("## Load the trained lesion model and the SAM2 leaf segmenter"),
    code("""
from agricl.pipeline import load_lesion_model
from agricl.leaf import SAM2LeafSegmenter

BEST = f'{DRIVE}/runs/{LESION_RUN}/best.pt'
assert os.path.exists(BEST), f'{BEST} not found: run notebook 01 (with SMOKE_TEST = False) first'
lesion_model = load_lesion_model(SAM2UNET, SIZE, CKPT, BEST, 'cuda')
leaf_segmenter = SAM2LeafSegmenter(SAM2UNET, SIZE, CKPT, device='cuda') if USE_SAM2_LEAF else None

OUT = f"{DRIVE}/runs/severity_{LESION_RUN}_{'sam2' if USE_SAM2_LEAF else 'exg'}_leaf"
os.makedirs(OUT, exist_ok=True)
print('results ->', OUT)
"""),
    md("## Severity with true vs. predicted lesions, seen vs. unseen diseases"),
    code("""
import json, random
from agricl.data.plantseg import load_records, split_seen_unseen
from agricl.eval_severity import severity_agreement

seen, unseen = split_seen_unseen(load_records(DATA))
groups = {'seen': [r for r in seen if r.split == 'test'], 'unseen': unseen}
if N_PER_GROUP:
    rng = random.Random(0)
    groups = {k: rng.sample(v, min(N_PER_GROUP, len(v))) for k, v in groups.items()}

summary = severity_agreement(groups, lesion_model, IMG_SIZE, 'cuda', leaf_segmenter,
                             out_csv=f'{OUT}/severity_per_image.csv')
json.dump(summary, open(f'{OUT}/severity_summary.json', 'w'), indent=2)
for g, s in summary.items():
    print(g, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in s.items()}))
"""),
    md("## Examples: leaf (green), lesions (red), boxes and severity"),
    code("""
import matplotlib.pyplot as plt, matplotlib.patches as patches, numpy as np
from agricl.data.plantseg import load_image
from agricl.pipeline import diagnose_severity

examples = groups['unseen'][:4] + groups['seen'][:2]
fig, ax = plt.subplots(len(examples), 2, figsize=(10, 4 * len(examples)))
for row, r in zip(ax, examples):
    img = load_image(r)
    d = diagnose_severity(img, lesion_model, IMG_SIZE, 'cuda', leaf_segmenter)
    over = np.array(img).astype(float)
    over[d.leaf > 0] = 0.6 * over[d.leaf > 0] + 0.4 * np.array([0, 200, 0])
    over[d.lesion > 0] = [255, 0, 0]
    row[0].imshow(img); row[0].set_title(r.disease)
    row[1].imshow(over.astype(np.uint8))
    row[1].set_title(f'{d.severity.percent:.1f}% {d.severity.level}, {len(d.boxes)} regions')
    for x0, y0, x1, y1 in d.boxes:
        row[1].add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, color='yellow', lw=1))
    for a in row: a.axis('off')
plt.tight_layout(); plt.show()
"""),
    md("""
## Next
* Compare `seen` and `unseen` in the summary: close values support the claim that severity works on unseen diseases.
* Run again with `USE_SAM2_LEAF = False` to compare the SAM2 leaf with the colour-index fallback.
* True severity accuracy (R², RMSE against real leaf labels) comes next, with the PDSNets dataset.
"""),
])

# ------------------------------------------------- 03: disease classifier
write("03_disease_classifier.ipynb", [
    md("""
# AgriCL-Net, step 3: disease classifier (Swin-T)

Fine-tunes **Swin-T** (pretrained on ImageNet-22k) on the **112 seen PlantSeg diseases**, using a square crop
around the lesions so the model looks at the symptoms, not the background. Rare diseases are sampled more
often (square-root class balancing).

After training it fits two things on the validation set:
* a **temperature** that makes confidence scores honest (calibration);
* an **unknown threshold** that keeps 95% of known-disease images; anything less confident is answered
  "Unknown, consult an expert".

It then reports top-1/top-3 accuracy and macro-F1 on the seen test split, and how many images of the
**three unseen diseases** are correctly flagged as unknown. This model is also the "joint training" upper
bound for the continual-learning step.

**Before you start:** Runtime > Change runtime type > **T4 GPU**. Run once with `SMOKE_TEST = True`
(40 images, 1 epoch), then set it to `False` and choose Runtime > Run all. Training resumes after a disconnect.
"""),
    md("## Settings"),
    code("""
MODEL = 'swin_tiny_patch4_window7_224.ms_in22k_ft_in1k'   # timm name; fixed 224 px input
BATCH = 32          # lower to 16 if out of memory
EPOCHS = 30
LR = 1e-4
SMOKE_TEST = True   # True: 40 images, 1 epoch. Set False for the real run.
"""),
    *BASE_SETUP,
    code("""
!pip -q install timm
RUN = 'classifier_' + MODEL.split('.')[0] + ('_smoke' if SMOKE_TEST else '')
OUT = f'{DRIVE}/runs/{RUN}'
print('results ->', OUT)
"""),
    md("## Model check: one batch forward and backward (GPU memory)"),
    code("""
import torch
from agricl.models.classifier import build_classifier

m = build_classifier(112, MODEL).cuda().train()
x = torch.randn(BATCH, 3, 224, 224, device='cuda')
with torch.autocast('cuda', dtype=torch.float16):
    loss = m(x).float().logsumexp(1).mean()
loss.backward()
print(f'parameters: {sum(p.numel() for p in m.parameters()) / 1e6:.1f} M, '
      f'peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB')
del m, x, loss
torch.cuda.empty_cache()
"""),
    md("## Train (resumes automatically from Drive)"),
    code("""
from agricl.train_classifier import ClsConfig, train, final_report

cfg = ClsConfig(
    data_root=DATA, out_dir=OUT, model_name=MODEL, batch_size=BATCH, lr=LR,
    epochs=1 if SMOKE_TEST else EPOCHS, limit=40 if SMOKE_TEST else 0, workers=2,
)
model = train(cfg)
"""),
    md("""
## Final evaluation

* `test_seen`: accuracy on known diseases, calibration error before/after temperature scaling, and how many
  known images are wrongly flagged as unknown (about 5% by design).
* `unseen`: share of the three held-out diseases flagged as unknown (higher is better), and AUROC for
  separating known from unseen images by confidence (1.0 = perfect, 0.5 = chance).
"""),
    code("""
results = final_report(cfg, model)
"""),
    md("## Training curve, weakest diseases and confidence on known vs. unseen images"),
    code("""
import json, csv, numpy as np, matplotlib.pyplot as plt
from agricl.calibration import softmax

hist = json.load(open(f'{OUT}/history.json'))
ep = [h['epoch'] for h in hist]
fig, ax = plt.subplots(1, 3, figsize=(15, 3))
ax[0].plot(ep, [h['train_loss'] for h in hist]); ax[0].set_title('train loss'); ax[0].set_xlabel('epoch')
ax[1].plot(ep, [h['val_top1'] for h in hist], label='top-1')
ax[1].plot(ep, [h['val_top3'] for h in hist], label='top-3'); ax[1].legend(); ax[1].set_title('validation accuracy')

cal = json.load(open(f'{OUT}/calibration.json'))
lg = np.load(f'{OUT}/logits.npz')
ax[2].hist(softmax(lg['test'], cal['temperature']).max(1), bins=30, alpha=0.6, density=True, label='known (test)')
ax[2].hist(softmax(lg['unseen'], cal['temperature']).max(1), bins=30, alpha=0.6, density=True, label='unseen diseases')
ax[2].axvline(cal['unknown_threshold'], color='k', ls='--', label='unknown threshold')
ax[2].set_title('calibrated confidence'); ax[2].legend()
plt.show()

rows = sorted(csv.DictReader(open(f'{OUT}/per_class.csv')), key=lambda r: float(r['accuracy']))
print('weakest 10 diseases on the test split:')
for r in rows[:10]:
    print(f"  {float(r['accuracy']):.2f}  ({r['test_images']} images)  {r['disease']}")
"""),
    md("""
## Next
* Smoke test passed? Set `SMOKE_TEST = False` in the settings cell and run all cells.
* Results: `MyDrive/Colab Notebooks/agricl-net/runs/<run name>/` (`best.pt`, `classes.json`, `calibration.json`, `results.json`,
  `per_class.csv`, `logits.npz`).
* The continual-learning step will compare against this model's accuracy as the upper bound.
"""),
])

# ------------------------------------------------- 04: continual learning
write("04_continual_learning.ipynb", [
    md("""
# AgriCL-Net, step 4: continual learning (learning new diseases without forgetting)

The 112 seen diseases are split **by crop into 5 rounds** (58 diseases first, then 4 rounds of 13-14).
The classifier learns round by round and, after each round, must recognise **every disease seen so far**
without being told which round an image came from.

Three methods start from the same round-0 model:

| Method | Trains each new round on | Role |
| --- | --- | --- |
| `finetune` | new round's images only | lower bound: shows forgetting |
| `replay` | + 20 saved images per old disease (herding) | common baseline |
| `replay_kd` | + knowledge distillation from the previous model + weight aligning | **AgriCL-Net** |

The upper bound is the classifier trained on all diseases at once (notebook 03).

**Before you start:** Runtime > Change runtime type > **T4 GPU**. Run once with `SMOKE_TEST = True`
(3 images per disease, 1 epoch per round), then set it to `False` and choose Runtime > Run all.
Progress is saved after every round, so a disconnect loses at most one round.
"""),
    md("## Settings"),
    code("""
MODEL = 'swin_tiny_patch4_window7_224.ms_in22k_ft_in1k'
N_ROUNDS = 5
BASE_EPOCHS = 15     # round 0
INC_EPOCHS = 10      # each later round
EXEMPLARS = 20       # saved images per disease (replay methods)
BATCH = 32
SMOKE_TEST = True    # True: 3 images per disease, 1 epoch per round. Set False for the real run.
"""),
    *BASE_SETUP,
    code("""
!pip -q install timm
RUN = 'continual_' + MODEL.split('.')[0] + ('_smoke' if SMOKE_TEST else '')
OUT = f'{DRIVE}/runs/{RUN}'
IMG_CACHE = f'{WORK}/plantseg_640'   # resized copies on local disk: much faster than decoding full photos
print('results ->', OUT)
"""),
    md("## Run all rounds for all three methods (resumes automatically)"),
    code("""
from agricl.cl.train_cl import CLConfig, run

cfg = CLConfig(
    data_root=DATA, out_dir=OUT, cache_dir=IMG_CACHE, model_name=MODEL, batch_size=BATCH,
    n_tasks=N_ROUNDS,
    base_epochs=1 if SMOKE_TEST else BASE_EPOCHS,
    inc_epochs=1 if SMOKE_TEST else INC_EPOCHS,
    exemplars_per_class=2 if SMOKE_TEST else EXEMPLARS,
    limit_per_class=3 if SMOKE_TEST else 0,
    workers=2,
)
results = run(cfg)
"""),
    md("""
## Results

* **Average incremental accuracy**: mean accuracy over all rounds (higher is better).
* **Final accuracy**: accuracy on all 112 diseases after the last round.
* **Forgetting**: how much accuracy earlier rounds lost by the end (lower is better).
* **Unseen flagged**: share of the three held-out diseases answered "Unknown".
"""),
    code("""
import json, os, numpy as np, matplotlib.pyplot as plt

rounds = json.load(open(f'{OUT}/rounds.json'))
seen_counts = np.cumsum([len(r['diseases']) for r in rounds])

joint = None
JOINT = f"{DRIVE}/runs/classifier_{MODEL.split('.')[0]}/results.json"
if os.path.exists(JOINT):
    joint = json.load(open(JOINT))['test_seen']['top1']

print(f"{'method':<11} {'avg incr. acc':>13} {'final acc':>10} {'forgetting':>11} {'unseen flagged':>15}")
for m, r in results.items():
    print(f"{m:<11} {r['average_incremental_accuracy']:>13.3f} {r['final_accuracy']:>10.3f} "
          f"{r['forgetting']:>11.3f} {r['calibration']['unseen_flagged_unknown']:>15.3f}")
if joint is not None:
    print(f"{'joint':<11} {'':>13} {joint:>10.3f}   (upper bound, notebook 03)")

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for m, r in results.items():
    ax[0].plot(seen_counts[:len(r['step_accuracy'])], r['step_accuracy'], marker='o', label=m)
if joint is not None:
    ax[0].axhline(joint, color='k', ls='--', label='joint (upper bound)')
ax[0].set_xlabel('diseases learned so far'); ax[0].set_ylabel('accuracy on all of them'); ax[0].legend()
ax[0].set_title('accuracy as new diseases are added')

acc = np.array(results['replay_kd']['accuracy_matrix'], float) if 'replay_kd' in results else None
if acc is not None:
    im = ax[1].imshow(acc, vmin=0, vmax=1, cmap='viridis')
    for i in range(acc.shape[0]):
        for j in range(acc.shape[1]):
            if not np.isnan(acc[i, j]):
                ax[1].text(j, i, f'{acc[i, j]:.2f}', ha='center', va='center', color='w', fontsize=8)
    ax[1].set_xlabel('round whose diseases are tested'); ax[1].set_ylabel('after training round')
    ax[1].set_title('replay_kd: accuracy per round'); fig.colorbar(im, ax=ax[1])
plt.tight_layout(); plt.show()
"""),
    md("""
## Next
* Smoke test passed? Set `SMOKE_TEST = False` and run all cells.
* Results: `MyDrive/Colab Notebooks/agricl-net/runs/<run name>/` (`results.json`, `rounds.json`, final model of each method).
* For the report: `replay_kd` should keep accuracy closer to the joint upper bound and forget less than
  `finetune` and `replay`.
"""),
])

# ------------------------------------------------- 05: app model bundle
write("05_app_bundle.ipynb", [
    md("""
# AgriCL-Net, step 5: package the trained models for the app

Collects everything the Streamlit app needs into one folder, `MyDrive/Colab Notebooks/agricl-net/app_bundle`, tests it on
a few photos (on GPU, and on CPU to show the speed on a laptop) and zips it for download.

**Needs:** a finished run of notebook 01 (lesion model), plus notebook 03 (joint classifier) or
notebook 04 (continual-learning classifier).
"""),
    md("## Settings"),
    code("""
SIZE = 'l'                    # lesion run settings from notebook 01
IMG_SIZE = 352
MODEL = 'swin_tiny_patch4_window7_224.ms_in22k_ft_in1k'
CLASSIFIER = 'continual'      # 'continual' (notebook 04, replay_kd) or 'joint' (notebook 03)
LEAF = 'sam2'                 # default leaf method in the app: 'sam2' or 'exg'
"""),
    *BASE_SETUP[2:4],
    *SAM2_SETUP,
    md("## Build the bundle"),
    code("""
import json, shutil
!pip -q install timm

BUNDLE = f'{DRIVE}/app_bundle'
os.makedirs(BUNDLE, exist_ok=True)
short = MODEL.split('.')[0]

lesion_run = f"{DRIVE}/runs/lesion_sam2unet_{SIZE.replace('+', 'p')}_{IMG_SIZE}"
assert os.path.exists(f'{lesion_run}/best.pt'), 'run notebook 01 (SMOKE_TEST = False) first'
shutil.copy(f'{lesion_run}/best.pt', f'{BUNDLE}/lesion_best.pt')
shutil.copy(CKPT, f'{BUNDLE}/{os.path.basename(CKPT)}')
shutil.copytree(SAM2UNET, f'{BUNDLE}/SAM2-UNet', dirs_exist_ok=True,
                ignore=shutil.ignore_patterns('.git', '*.jpg', '*.drawio'))

if CLASSIFIER == 'joint':
    run = f'{DRIVE}/runs/classifier_{short}'
    assert os.path.exists(f'{run}/best.pt'), 'run notebook 03 (SMOKE_TEST = False) first'
    shutil.copy(f'{run}/best.pt', f'{BUNDLE}/classifier.pt')
    shutil.copy(f'{run}/classes.json', f'{BUNDLE}/classes.json')
    shutil.copy(f'{run}/calibration.json', f'{BUNDLE}/calibration.json')
    kind = 'timm'
else:
    run = f'{DRIVE}/runs/continual_{short}'
    assert os.path.exists(f'{run}/replay_kd_final.pt'), 'run notebook 04 (SMOKE_TEST = False) first'
    shutil.copy(f'{run}/replay_kd_final.pt', f'{BUNDLE}/classifier.pt')
    rounds = json.load(open(f'{run}/rounds.json'))
    json.dump([d for r in rounds for d in r['diseases']], open(f'{BUNDLE}/classes.json', 'w'), indent=1)
    cal = json.load(open(f'{run}/results.json'))['replay_kd']['calibration']
    json.dump({'temperature': cal['temperature'], 'unknown_threshold': cal['unknown_threshold']},
              open(f'{BUNDLE}/calibration.json', 'w'), indent=2)
    kind = 'incremental'

json.dump({
    'lesion': {'size': SIZE, 'img_size': IMG_SIZE, 'weights': 'lesion_best.pt',
               'sam2_checkpoint': os.path.basename(CKPT), 'sam2unet_repo': 'SAM2-UNet'},
    'classifier': {'kind': kind, 'model_name': MODEL, 'img_size': 224, 'weights': 'classifier.pt',
                   'classes': 'classes.json', 'calibration': 'calibration.json'},
    'leaf': {'method': LEAF},
}, open(f'{BUNDLE}/agricl_bundle.json', 'w'), indent=2)
!ls -la "{BUNDLE}"
"""),
    md("## Test the bundle on unseen-disease and seen-disease photos (GPU, then CPU)"),
    code("""
import time, random
from PIL import Image
from agricl.predictor import AgriCLPredictor

DATA = f'{WORK}/data/plantseg'
if not os.path.exists(f'{DATA}/Metadata.csv'):
    if not os.path.exists(f'{CACHE}/plantseg.zip'):
        !wget -q --show-progress -O "{CACHE}/plantseg.zip" "https://zenodo.org/records/17719108/files/plantseg.zip?download=1"
    !unzip -q "{CACHE}/plantseg.zip" -d "{WORK}/data"
from agricl.data.plantseg import load_image, load_records, split_seen_unseen
seen, unseen = split_seen_unseen(load_records(DATA))
samples = random.Random(0).sample(unseen, 2) + random.Random(0).sample([r for r in seen if r.split == 'test'], 2)

for device in ('cuda', 'cpu'):
    p = AgriCLPredictor(BUNDLE, device=device)
    p.diagnose(load_image(samples[0]))  # warm-up
    for r in samples:
        t = time.time()
        d = p.diagnose(load_image(r))
        print(f"[{device}] true: {r.disease:<28} -> {d.decision.status:<10} {str(d.decision.disease):<28} "
              f"severity {d.severity.percent:5.1f}% {d.severity.level:<8} {time.time() - t:5.1f} s")
    del p
"""),
    md("## Zip for download"),
    code("""
shutil.make_archive(f'{DRIVE}/agricl_app_bundle', 'zip', BUNDLE)
print(f"{DRIVE}/agricl_app_bundle.zip", os.path.getsize(f'{DRIVE}/agricl_app_bundle.zip') // 2**20, 'MB')
"""),
    md("""
## Next
Download `MyDrive/Colab Notebooks/agricl-net/agricl_app_bundle.zip`, unzip it to `AGRI-NET/models/bundle/` on your computer and
start the app (see the README, section "Run the app"). The CPU times above are roughly what a laptop will need
per photo; choose the colour-index leaf method in the app's sidebar to make it faster.
"""),
])

# ------------------------------------------------- 06: edge models
write("06_edge_models.ipynb", [
    md("""
# AgriCL-Net, step 6: edge models (offline, Raspberry Pi)

Distils two small **student** models from the accurate **teachers**, exports them to ONNX and quantizes them to
**INT8**, then measures size, speed and accuracy before and after. Each model goes into the bundle as INT8 only if
INT8 loses at most 2 points of accuracy; otherwise the full-precision (FP32) file is used:

| Task | Teacher | Student |
| --- | --- | --- |
| Lesion segmentation | SAM2-UNet (notebook 01) | LinkNet-ResNet18 (about 11.5 M parameters) |
| Disease classification | Swin-T (notebook 03 or 04) | MobileNetV3-Large |

The result is an **edge bundle** that runs with ONNX Runtime + NumPy only (no PyTorch), with the colour-index
leaf mask. The app also accepts it, so it can run fully offline.

**Needs:** finished runs of notebook 01 and of notebook 03 or 04, and a T4 GPU. Run once with `SMOKE_TEST = True`,
then set it to `False` and run all. Both trainings resume after a disconnect.
"""),
    md("## Settings"),
    code("""
SIZE = 'l'               # lesion teacher (notebook 01)
IMG_SIZE = 352
MODEL = 'swin_tiny_patch4_window7_224.ms_in22k_ft_in1k'
TEACHER = 'continual'    # classifier teacher: 'continual' (notebook 04, replay_kd) or 'joint' (notebook 03)
CLS_EPOCHS = 30
SEG_EPOCHS = 40
SMOKE_TEST = True        # True: 40 images per split, 1 epoch each. Set False for the real run.
"""),
    *SETUP,
    code("""
!pip -q install timm onnx onnxruntime
import json, shutil
RUN = f'edge_{TEACHER}' + ('_smoke' if SMOKE_TEST else '')
OUT = f'{DRIVE}/runs/{RUN}'
os.makedirs(OUT, exist_ok=True)
IMG_CACHE = f'{WORK}/plantseg_640'
short = MODEL.split('.')[0]

lesion_teacher = f"{DRIVE}/runs/lesion_sam2unet_{SIZE.replace('+', 'p')}_{IMG_SIZE}/best.pt"
assert os.path.exists(lesion_teacher), 'run notebook 01 (SMOKE_TEST = False) first'
if TEACHER == 'joint':
    run = f'{DRIVE}/runs/classifier_{short}'
    teacher_weights, teacher_classes, kind = f'{run}/best.pt', f'{run}/classes.json', 'timm'
else:
    run = f'{DRIVE}/runs/continual_{short}'
    teacher_weights, kind = f'{run}/replay_kd_final.pt', 'incremental'
    teacher_classes = f'{OUT}/teacher_classes.json'
    json.dump([d for r in json.load(open(f'{run}/rounds.json')) for d in r['diseases']], open(teacher_classes, 'w'))
assert os.path.exists(teacher_weights), f'{teacher_weights} not found: run notebook 03 or 04 first'
print('results ->', OUT)
"""),
    md("## Distil the classifier student (MobileNetV3)"),
    code("""
from agricl.edge_train import EdgeConfig, distill_classifier, distill_lesion

cfg = EdgeConfig(
    data_root=DATA, out_dir=OUT, cache_dir=IMG_CACHE,
    sam2unet_repo=SAM2UNET, sam2_size=SIZE, sam2_checkpoint=CKPT, lesion_teacher=lesion_teacher, lesion_size=IMG_SIZE,
    classifier_teacher_kind=kind, classifier_teacher_weights=teacher_weights,
    classifier_teacher_classes=teacher_classes, teacher_model_name=MODEL,
    cls_epochs=1 if SMOKE_TEST else CLS_EPOCHS, seg_epochs=1 if SMOKE_TEST else SEG_EPOCHS,
    limit=40 if SMOKE_TEST else 0,
)
cls_results = distill_classifier(cfg)
"""),
    md("## Distil the lesion student (LinkNet-ResNet18)"),
    code("""
seg_results = distill_lesion(cfg)
"""),
    md("## Export to ONNX, quantize to INT8, and compare size, speed and accuracy"),
    code("""
import random, numpy as np, pandas as pd, torch
from agricl.edge import OnnxModel
from agricl.edge_eval import (classifier_inputs, classifier_top1, file_mb, latency_ms, lesion_inputs,
                              lesion_scores, quantize_int8, rebuild_bundle)
from agricl.edge_train import export_onnx, splits
from agricl.models.classifier import build_classifier
from agricl.models.linknet import LinkNet18

data = splits(cfg)
EDGE = f'{OUT}/edge_bundle'
os.makedirs(EDGE, exist_ok=True)
classes = json.load(open(f'{OUT}/classifier/classes.json'))
c2i = {d: i for i, d in enumerate(classes)}

clf = build_classifier(len(classes), cfg.student_classifier, pretrained=False)
clf.load_state_dict(torch.load(f'{OUT}/classifier/best.pt', map_location='cpu', weights_only=True))
seg = LinkNet18(pretrained=False)
seg.load_state_dict(torch.load(f'{OUT}/lesion/best.pt', map_location='cpu', weights_only=True))
export_onnx(clf, f'{EDGE}/classifier_fp32.onnx', 224)
export_onnx(seg, f'{EDGE}/lesion_fp32.onnx', IMG_SIZE)

calib = random.Random(0).sample(data['train'], min(100, len(data['train'])))
quantize_int8(f'{EDGE}/classifier_fp32.onnx', f'{EDGE}/classifier_int8.onnx', classifier_inputs(calib, 224))
quantize_int8(f'{EDGE}/lesion_fp32.onnx', f'{EDGE}/lesion_int8.onnx', lesion_inputs(calib, IMG_SIZE))

test = random.Random(1).sample(data['test_seen'], min(300, len(data['test_seen'])))
cls_x, seg_x = classifier_inputs(test, 224), lesion_inputs(test, IMG_SIZE)
labels = np.array([c2i[r.disease] for r in test])
rows = []
for task, prec in [('classifier', 'fp32'), ('classifier', 'int8'), ('lesion', 'fp32'), ('lesion', 'int8')]:
    path = f'{EDGE}/{task}_{prec}.onnx'
    m1, mall = OnnxModel(path, threads=1), OnnxModel(path)
    x = cls_x if task == 'classifier' else seg_x
    acc = (classifier_top1(mall, x, labels) if task == 'classifier'
           else lesion_scores(mall, test, x)['mean_dice'])
    rows.append({'model': task, 'precision': prec, 'size_mb': round(file_mb(path), 1),
                 'ms_1_thread': round(latency_ms(m1, x[0]), 1), 'ms_all_threads': round(latency_ms(mall, x[0]), 1),
                 'accuracy': round(acc, 4), 'metric': 'top-1' if task == 'classifier' else 'mean Dice'})
table = pd.DataFrame(rows)
table.to_csv(f'{OUT}/edge_benchmark.csv', index=False)
print(f'Colab CPU cores: {os.cpu_count()} (a Raspberry Pi 4 has 4)')

# bundle: INT8 only where it loses at most 2 points; the other file goes to edge_unused/
shutil.copy(f'{OUT}/classifier/classes.json', f'{EDGE}/classes.json')
shutil.copy(f'{OUT}/classifier/calibration.json', f'{EDGE}/calibration.json')
json.dump({'lesion': {'onnx': 'lesion_fp32.onnx', 'img_size': IMG_SIZE},
           'classifier': {'onnx': 'classifier_fp32.onnx', 'img_size': 224,
                          'classes': 'classes.json', 'calibration': 'calibration.json'}},
          open(f'{EDGE}/edge_bundle.json', 'w'), indent=2)
print('bundle precision:', rebuild_bundle(OUT, max_drop=0.02))
table
"""),
    md("""
**How to read it:** INT8 files should be about 4x smaller and usually faster on CPU, with a small accuracy drop.
Some networks quantize badly (in our run the MobileNetV3 classifier lost 12.7 points), which is why each model's
precision is chosen from this table.
Teacher accuracy for comparison: `cls_results['teacher']` below, and notebook 01's `results.json`.
"""),
    code("""
print('classifier teacher vs student (test, top-1):',
      round(cls_results['teacher']['top1'], 4), 'vs', round(cls_results['student']['top1'], 4))
print('lesion student (full resolution):', json.dumps(seg_results, indent=1))
"""),
    md("## Try the edge bundle on a few photos (ONNX Runtime only)"),
    code("""
from agricl.data.plantseg import load_image
from agricl.edge import EdgePredictor

p = EdgePredictor(EDGE)
for r in random.Random(2).sample(data['unseen'], 2) + random.Random(2).sample(data['test_seen'], 2):
    d = p.diagnose(load_image(r))
    print(f"true: {r.disease:<28} -> {d.decision.status:<10} {str(d.decision.disease):<28} "
          f"severity {d.severity.percent:5.1f}% {d.severity.level:<8} {sum(d.timings.values()) * 1000:5.0f} ms")
shutil.make_archive(f'{DRIVE}/agricl_edge_bundle', 'zip', EDGE)
print(f"{DRIVE}/agricl_edge_bundle.zip", os.path.getsize(f'{DRIVE}/agricl_edge_bundle.zip') // 2**20, 'MB')
"""),
    md("""
## On a Raspberry Pi
1. Raspberry Pi OS Bookworm **64-bit**, Python 3.11 to 3.14.
2. Copy the project and unzip `agricl_edge_bundle.zip` to `models/edge_bundle/`.
3. `pip install -r requirements-edge.txt`
4. `python scripts/edge_benchmark.py --bundle models/edge_bundle --images <folder of leaf photos>`
5. Or start the app: `streamlit run app/streamlit_app.py` and set the bundle folder to `models/edge_bundle`.
"""),
])

# ------------------------------------------------- 06b: fix an existing edge bundle
write("06b_fix_edge_bundle.ipynb", [
    md("""
# AgriCL-Net, step 6b: fix the edge bundle without retraining

Edge bundles made before the precision was chosen per model use **INT8 for both** models, but the INT8 MobileNetV3
classifier loses 12.7 top-1 points (75.7% -> 63.0%). This notebook re-reads notebook 06's benchmark, keeps INT8
only where it loses at most 2 points (in our run: the lesion model), points `edge_bundle.json` at the full-precision
classifier and writes a new `agricl_edge_bundle.zip`. Nothing is retrained; a CPU runtime is enough (about 5 minutes).

**Kaggle input** (*File > Add input > Your Work*): the output of **notebook 06**. On Colab the run is read from Drive.
"""),
    md("## Settings"),
    code("""
EDGE_RUN = 'edge_continual'   # notebook 06 run
MAX_DROP = 0.02               # largest accuracy loss accepted for INT8
SKIP_FILES = ('*.pt', '*.pth', '*.zip', '*.npz')   # copy the ONNX files, not the training weights
"""),
    *BASE_SETUP[2:4],
    md("## Rebuild the bundle and check that it runs"),
    code("""
!pip -q install onnxruntime
import json, numpy as np
from PIL import Image
from agricl.edge import EdgePredictor
from agricl.edge_eval import rebuild_bundle

OUT = f'{DRIVE}/runs/{EDGE_RUN}'
print('benchmark:\\n' + open(f'{OUT}/edge_benchmark.csv').read())
print('bundle precision:', rebuild_bundle(OUT, max_drop=MAX_DROP))
print(open(f'{OUT}/edge_bundle/edge_bundle.json').read())

p = EdgePredictor(f'{OUT}/edge_bundle')   # loads the chosen ONNX files
img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8))
d = p.diagnose(img)
print('test photo (random pixels):', d.decision.status, '|', f"{sum(d.timings.values()) * 1000:.0f} ms")

shutil.make_archive(f'{DRIVE}/agricl_edge_bundle', 'zip', f'{OUT}/edge_bundle')
print(f"{DRIVE}/agricl_edge_bundle.zip", os.path.getsize(f'{DRIVE}/agricl_edge_bundle.zip') // 2**20, 'MB')
!ls -la "{OUT}/edge_bundle"
"""),
    md("""
## Next
Download `agricl-net/agricl_edge_bundle.zip` from the *Output* tab and unzip it next to the app; run the app with
the edge models (see the README).
"""),
])

# ------------------------------------------------- 07: results report
write("07_results_report.ipynb", [
    md("""
# AgriCL-Net, step 7: results report

Collects the results of every finished run (smoke tests excluded) into `agricl-net/report/`:

* `report.md`: all results as tables, ready to copy into the documentation;
* `key_claim.png`: seen vs. unseen diseases (the project's main claim);
* `continual_learning.png`: accuracy as new diseases are added, per method;
* `edge.png`: size and speed of the edge models, FP32 vs. INT8;
* `pdsnets_error.png` and `pdsnets_scatter.png`: true severity on the PDSNets field photos (notebook 08).

Steps that have not been run yet are marked "Not run yet". No GPU needed: a CPU runtime is enough.

**Kaggle inputs** (*File > Add input > Your Work*): the outputs of **notebook 08** (it also holds the runs of
notebooks 01, 03, 04 and 06) and **notebook 02**. Only the result files are copied; model weights are skipped.
On Colab the runs are read from Google Drive.
"""),
    md("## Settings"),
    code("""
SKIP_FILES = ('*.pt', '*.pth', '*.onnx', '*.data', '*.zip', '*.npz')   # weights are not needed for the report
"""),
    *BASE_SETUP[2:4],
    md("## Build the report"),
    code("""
from IPython.display import Markdown, display
from agricl.report import build_report, collect

RUNS = f'{DRIVE}/runs'
REPORT = f'{DRIVE}/report'
os.makedirs(REPORT, exist_ok=True)
md_text = build_report(RUNS)
open(f'{REPORT}/report.md', 'w').write(md_text)
res = collect(RUNS)
display(Markdown(md_text))
"""),
    md("## Charts"),
    code("""
import json, numpy as np, matplotlib.pyplot as plt

def save(fig, name):
    fig.tight_layout(); fig.savefig(f'{REPORT}/{name}', dpi=200); plt.show()

# 1. key claim: seen vs unseen
bars = []
for name, r in res['lesion'].items():
    bars.append(('Lesion Dice', r['test_seen']['mean_dice'], r['unseen']['mean_dice']))
for name, r in res['severity'].items():
    bars.append(('Severity R²', r['seen']['severity_r2'], r['unseen']['severity_r2']))
if bars:
    fig, ax = plt.subplots(figsize=(6, 3.5))
    x = np.arange(len(bars))
    ax.bar(x - 0.18, [b[1] for b in bars], 0.36, label='seen diseases', color='#2e7d32')
    ax.bar(x + 0.18, [b[2] for b in bars], 0.36, label='unseen diseases', color='#f9a825')
    ax.set_xticks(x, [b[0] for b in bars]); ax.set_ylim(0, 1); ax.legend()
    ax.set_title('Lesions and severity on diseases never seen in training')
    save(fig, 'key_claim.png')
else:
    print('key claim: run notebooks 01 and 02 first')

# 2. continual learning curve
for name, methods in res['continual'].items():
    rounds = json.load(open(f'{RUNS}/{name}/rounds.json'))
    seen = np.cumsum([len(r['diseases']) for r in rounds])
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for m, r in methods.items():
        ax.plot(seen[:len(r['step_accuracy'])], r['step_accuracy'], marker='o', label=m)
    joint = next(iter(res['classifier'].values()), {}).get('test_seen', {}).get('top1')
    if joint is not None:
        ax.axhline(joint, color='k', ls='--', label='joint (upper bound)')
    ax.set_xlabel('diseases learned so far'); ax.set_ylabel('accuracy on all of them'); ax.set_ylim(0, 1)
    ax.legend(); ax.set_title('Learning new diseases without forgetting')
    save(fig, 'continual_learning.png')

# 3. edge models
for name, r in res['edge'].items():
    if not r.get('benchmark'):
        continue
    b = r['benchmark']
    labels = [f"{x['model']}\\n{x['precision']}" for x in b]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
    ax[0].bar(labels, [float(x['size_mb']) for x in b], color='#2e7d32'); ax[0].set_title('size (MB)')
    ax[1].bar(labels, [float(x['ms_1_thread']) for x in b], color='#1565c0'); ax[1].set_title('ms per image, 1 CPU thread')
    save(fig, 'edge.png')
"""),
    md("## True severity on PDSNets (notebook 08), test half"),
    code("""
import csv
SHORT = {'full_sam2_leaf': 'Full system', 'lesion_model_true_leaf': 'Lesion model + true leaf',
         'true_lesion_sam2_leaf': 'True lesions + SAM2 leaf', 'true_lesion_sam2v1_leaf': 'True lesions + SAM2 leaf v1',
         'colour_leaf_v1': 'Colour-index leaf', 'edge_v1': 'Edge models'}
for name, r in res['pdsnets'].items():
    systems = [m for m in SHORT if m in r]
    err = [r[m].get('by_split', {}).get('test', r[m]['all'])['severity_rmse'] for m in systems]
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.barh([SHORT[m] for m in systems][::-1], err[::-1], color='#2e7d32')
    for y, e in enumerate(err[::-1]):
        ax.text(e + 0.5, y, f'{e:.1f}', va='center')
    ax.set_xlim(0, max(err) * 1.15)
    ax.set_xlabel('severity error, RMSE (percentage points)')
    fig.suptitle('True severity on 3 unseen diseases (PDSNets, test half)')
    save(fig, 'pdsnets_error.png')

    rows = [x for x in csv.DictReader(open(f'{RUNS}/{name}/pdsnets_per_image.csv')) if x['split'] == 'test']
    pair = [m for m in ('full_sam2_leaf', 'true_lesion_sam2_leaf') if m in r]
    fig, axes = plt.subplots(1, len(pair), figsize=(4.5 * len(pair), 4), squeeze=False)
    colours = {'apple rust': '#c62828', 'soybean bacterial blight': '#1565c0', 'wheat stripe rust': '#f9a825'}
    for ax, m in zip(axes[0], pair):
        for d, c in colours.items():
            pts = [(float(x['severity_true']), float(x['severity_est'])) for x in rows
                   if x['system'] == m and x['disease'] == d]
            if pts:
                ax.scatter(*zip(*pts), s=12, color=c, label=d, alpha=0.8)
        ax.plot([0, 100], [0, 100], 'k--', lw=1)
        ax.set_xlim(0, 100); ax.set_ylim(0, 100)
        ax.set_xlabel('true severity (%)'); ax.set_ylabel('estimated severity (%)')
        ax.set_title(SHORT[m])
    axes[0][0].legend(fontsize=8)
    save(fig, 'pdsnets_scatter.png')
if not res['pdsnets']:
    print('PDSNets: attach the output of notebook 08')
!ls -la "{REPORT}"
"""),
    md("""
## Next
Copy the tables from `report.md` and the charts into the documentation ("Submission Document.docx" and "Detailed Document.docx") and the presentation.
On Kaggle the report is in the notebook's *Output* tab (`agricl-net/report/`).
"""),
])

# ------------------------------------------------- 08: true severity on PDSNets
write("08_pdsnets_severity.ipynb", [
    md("""
# AgriCL-Net, step 8: true severity on the PDSNets field dataset

PDSNets (Field-PDD, Zhao et al. 2025) labels the **leaf** and the **disease spots** of 240 field photos, so it gives
the true severity = spots / leaf x 100. Its three diseases (soybean bacterial blight, wheat stripe rust, cedar apple
rust) are exactly the ones **held out of all training**, so every number here is on diseases the models never saw.

Several "systems" are compared on the same photos, which separates the two sources of error:

| System | Lesions | Leaf | What it shows |
| --- | --- | --- | --- |
| `full_sam2_leaf` | SAM2-UNet | SAM2, anchored on the lesions | the full app |
| `lesion_model_true_leaf` | SAM2-UNet | true | error of the lesion model alone |
| `true_lesion_sam2_leaf` | true | SAM2, anchored on the lesions | error of the leaf mask alone |
| `colour_leaf` | SAM2-UNet | colour index, green regions touching the lesions | the offline leaf fallback |
| `edge` | LinkNet INT8 (notebook 06) | colour index, as above | the edge version |

Systems ending in `_v1` use the original leaf masks (SAM2 prompted from the green-index mask; the whole green-index
mask), for comparison. Each photo is in a fixed half: **dev** is for choosing between leaf methods, **test** is for
reporting, so the choice is not tuned on the reported numbers.

**Needs:** a T4 GPU, Internet, and these inputs (*File > Add input*):
* the **output of notebook 06** (it also contains notebook 01's lesion model); or notebook 01's output alone, then
  the `edge` system is skipped;
* the dataset **"Field-acquired Plant Disease Dataset"** (alexzcheny/testdataset). If it is not attached, it is
  downloaded with `kagglehub`.
"""),
    md("## Settings"),
    code("""
SIZE = 'l'                   # must match the lesion run from notebook 01
IMG_SIZE = 352
LESION_RUN = f"lesion_sam2unet_{SIZE.replace('+', 'p')}_{IMG_SIZE}"
EDGE_RUN = 'edge_continual'  # notebook 06 run; '' skips the edge system
LIMIT = None                 # number of photos; None = all 240 (use 12 for a quick test)
"""),
    *BASE_SETUP[:4],
    *SAM2_SETUP,
    md("## PDSNets dataset and a check of the label colours"),
    code("""
import glob, json, random
from collections import Counter
import numpy as np
from PIL import Image
from agricl.data.pdsnets import BACKGROUND, HEALTHY, SPOT, find_root, load_label, load_records

if ON_KAGGLE and glob.glob('/kaggle/input/**/*_label.png', recursive=True):
    PDS = find_root('/kaggle/input')
else:
    import kagglehub
    PDS = find_root(kagglehub.dataset_download('alexzcheny/testdataset'))
records = load_records(PDS)
if LIMIT:
    records = random.Random(0).sample(records, LIMIT)
print(PDS, len(records), 'photos:', dict(Counter(r.disease for r in records)))

# label check: raw values should be black / gray / white; the decoded classes must all appear
raw, decoded = Counter(), Counter()
for r in records[::max(1, len(records) // 20)]:
    vals, counts = np.unique(np.asarray(Image.open(r.label).convert('L')), return_counts=True)
    raw.update(dict(zip(vals.tolist(), counts.tolist())))
    decoded.update(np.unique(load_label(r)).tolist())
print('label mode:', Image.open(records[0].label).mode, '| most common raw values:', raw.most_common(6))
print('photos containing background / healthy / spot:', [decoded[c] for c in (BACKGROUND, HEALTHY, SPOT)])
assert decoded[HEALTHY] and decoded[SPOT], 'label colours not recognised: check decode_label'
"""),
    md("## Load the models"),
    code("""
!pip -q install onnxruntime
import torch
from agricl.eval_pdsnets import clip_to, evaluate_pdsnets
from agricl.leaf import SAM2LeafSegmenter, anchored_vegetation_mask, vegetation_mask
from agricl.pipeline import load_lesion_model
from agricl.train_lesion import predict_mask

BEST = f'{DRIVE}/runs/{LESION_RUN}/best.pt'
assert os.path.exists(BEST), f'{BEST} not found: attach the output of notebook 06 (or 01)'
lesion_model = load_lesion_model(SAM2UNET, SIZE, CKPT, BEST, 'cuda')
sam_leaf = SAM2LeafSegmenter(SAM2UNET, SIZE, CKPT, device='cuda')

EDGE_DIR = f'{DRIVE}/runs/{EDGE_RUN}/edge_bundle'
edge = None
if EDGE_RUN and os.path.exists(f'{EDGE_DIR}/edge_bundle.json'):
    from agricl.edge import EdgePredictor, lesion_from_logits, to_input
    edge = EdgePredictor(EDGE_DIR)
print('edge system:', 'yes' if edge else 'skipped (no notebook 06 output)')

OUT = f'{DRIVE}/runs/pdsnets_{LESION_RUN}'
os.makedirs(OUT, exist_ok=True)
print('results ->', OUT)
"""),
    md("## Evaluate every system on every photo"),
    code("""
def pred(img, cache):
    if 'pred' not in cache:
        cache['pred'] = predict_mask(lesion_model, img, IMG_SIZE, 'cuda')
    return cache['pred']

def sam(rgb, lesion, prompt):
    return sam_leaf.segment(rgb, lesion, prompt=prompt)

# new leaf masks anchored on the lesions; '_v1' = the original masks, for comparison
systems = {
    'full_sam2_leaf': lambda img, rgb, spot, leaf, c: (pred(img, c), sam(rgb, pred(img, c), 'lesion')),
    'full_sam2v1_leaf': lambda img, rgb, spot, leaf, c: (pred(img, c), sam(rgb, pred(img, c), 'vegetation')),
    'lesion_model_true_leaf': lambda img, rgb, spot, leaf, c: (clip_to(pred(img, c), leaf), leaf),
    'true_lesion_sam2_leaf': lambda img, rgb, spot, leaf, c: (spot, sam(rgb, spot, 'lesion')),
    'true_lesion_sam2v1_leaf': lambda img, rgb, spot, leaf, c: (spot, sam(rgb, spot, 'vegetation')),
    'colour_leaf': lambda img, rgb, spot, leaf, c: (pred(img, c), anchored_vegetation_mask(rgb, pred(img, c))),
    'colour_leaf_v1': lambda img, rgb, spot, leaf, c: (pred(img, c), vegetation_mask(rgb, pred(img, c))),
}
if edge:
    def edge_lesion(img, rgb, c):
        if 'edge' not in c:
            c['edge'] = lesion_from_logits(edge.lesion_model(to_input(img, edge.lesion_size)), rgb.shape[:2])
        return c['edge']
    systems['edge'] = lambda img, rgb, spot, leaf, c: (
        edge_lesion(img, rgb, c), anchored_vegetation_mask(rgb, edge_lesion(img, rgb, c)))
    systems['edge_v1'] = lambda img, rgb, spot, leaf, c: (
        edge_lesion(img, rgb, c), vegetation_mask(rgb, edge_lesion(img, rgb, c)))

with torch.no_grad():
    summary = evaluate_pdsnets(records, systems, out_csv=f'{OUT}/pdsnets_per_image.csv', progress=40)
json.dump(summary, open(f'{OUT}/pdsnets_summary.json', 'w'), indent=2)

# printed (not a table display) so the numbers also appear in the Kaggle log
keys = ['images', 'severity_r2', 'severity_rmse', 'severity_mae', 'level_accuracy', 'mean_lesion_dice',
        'mean_leaf_iou', 'mean_true_severity']
print('system | group | ' + ' | '.join(keys))
for name, s in summary.items():
    groups = [('all', s['all'])] + list(s['by_split'].items()) + list(s['by_disease'].items())
    for group, v in groups:
        print(f'{name} | {group} | ' + ' | '.join(str(round(v[k], 3)) for k in keys))
"""),
    md("## Examples: true label vs. the full system"),
    code("""
import matplotlib.pyplot as plt
from agricl.data.pdsnets import load_image
from agricl.severity import compute_severity, severity_from_pdsnets_label

examples = [next(r for r in records if r.disease == d) for d in sorted({r.disease for r in records})]
fig, ax = plt.subplots(len(examples), 3, figsize=(12, 4 * len(examples)), squeeze=False)
for row, r in zip(ax, examples):
    label = load_label(r)
    img = load_image(r, label.shape[::-1])
    rgb = np.array(img)
    lesion = predict_mask(lesion_model, img, IMG_SIZE, 'cuda')
    leaf = sam_leaf.segment(rgb, lesion, prompt='lesion')
    over = rgb.astype(float)
    over[leaf > 0] = 0.6 * over[leaf > 0] + 0.4 * np.array([0, 200, 0])
    over[lesion > 0] = [255, 0, 0]
    row[0].imshow(img); row[0].set_title(r.disease)
    row[1].imshow(label, cmap='gray', vmin=0, vmax=2)
    row[1].set_title(f'true: {severity_from_pdsnets_label(label, HEALTHY, SPOT):.1f}%')
    row[2].imshow(over.astype(np.uint8))
    row[2].set_title(f'predicted: {compute_severity(leaf, lesion).percent:.1f}%')
    for a in row: a.axis('off')
plt.tight_layout(); fig.savefig(f'{OUT}/examples.png', dpi=120); plt.show()
"""),
    md("""
## How to read it
* `lesion_model_true_leaf` vs. `true_lesion_sam2_leaf`: whichever has the larger RMSE is the main source of
  severity error (lesion model or leaf mask).
* `full_sam2_leaf` is what the app reports; `edge` is what the offline version reports.
* Notebook 02 could only compare against a predicted leaf on PlantSeg (RMSE 18 to 20 points); this notebook
  measures severity against a true leaf.
* Then run notebook 07 (results report) with this notebook's output attached as well.
"""),
])

# ------------------------------------------------- 09: plant and health check
write("09_plant_health_check.ipynb", [
    md("""
# AgriCL-Net, step 9: plant and health check

The disease classifier only learned diseases, so it calls **every** photo diseased (also healthy leaves and
healthy fruit) and sometimes names a disease of the wrong crop. This notebook trains a small extra model
(MobileNetV3, about 4 M parameters) that looks at the whole photo and answers two questions first:

1. **Which plant is it?** One of the 34 PlantSeg plants, or "other" (fruit and vegetables of other plants).
2. **Is it healthy or diseased?**

The app then says "healthy" for healthy photos, limits the disease list to diseases of the recognised plant,
and says "plant not supported" when the plant is not one of the 34.

| Photos | Source | Licence |
| --- | --- | --- |
| Diseased leaves and fruit, 34 plants | PlantSeg v7 (Zenodo, downloaded below) | CC BY-NC 4.0 |
| Healthy leaves, 30 of the 34 plants (field photos) | PlantWild v1 (Hugging Face, 2.7 GB, downloaded below) | CC BY-NC-ND 4.0 |
| Healthy fruit and vegetables, white background | Fruits-360 (`moltean/fruits`) | CC BY-SA 4.0 |
| Fresh fruit and vegetables, phone photos | Fresh and Stale Images (`raghavrpotdar/fresh-and-stale-images-of-fruits-and-vegetables`) | CC0 |
| Good-quality fruit, phone photos | FruitNet (`shashwatwork/fruitnet-indian-fruits-dataset-with-quality`) | CC BY-SA 4.0 |
| Healthy and diseased leaves of wheat, rice, cabbage, cauliflower, cucumber | Multiple Plant Diseases (`samareshkumar/multipleplantdiseases`) | CC0 |

Images are only used for training here and are not redistributed. The three held-out diseases stay out of
training, so the "unseen" result shows whether the plant is still recognised on a disease the model never saw.

Multiple Plant Diseases gives wheat its only healthy photos. Its corn, capsicum, potato and tomato folders are
PlantVillage copies and are not used.

**Needs:** GPU T4, Internet on, and the four Kaggle datasets attached with *File > Add input* (search the names
in the table). If one is not attached it is downloaded with `kagglehub` (slower). Run once with
`SMOKE_TEST = True` (a few photos, 1 epoch), then set it to `False` and *Save Version* (about 1 hour).
"""),
    md("## Settings"),
    code("""
EPOCHS = 15
BATCH = 64
SMOKE_TEST = True   # True: 30 photos per source and split, 1 epoch. Set False for the real run.
"""),
    *BASE_SETUP,
    code("""
!pip -q install timm onnx onnxruntime
RUN = 'plant_check' + ('_smoke' if SMOKE_TEST else '')
OUT = f'{DRIVE}/runs/{RUN}'
print('results ->', OUT)
"""),
    md("## PlantWild v1: healthy leaves only (the 2.7 GB zip is read, only the healthy folders are unpacked)"),
    code("""
import zipfile
from agricl.plant_check import PLANTS
PW_ZIP = f'{CACHE}/plantwild.zip'
if not os.path.exists(PW_ZIP):
    !wget -q --show-progress -O "{PW_ZIP}" "https://huggingface.co/datasets/uqtwei2/PlantWild/resolve/main/plantwild.zip"
PLANTWILD = f'{WORK}/data/plantwild'
if not os.path.exists(f'{PLANTWILD}/trainval.txt'):
    with zipfile.ZipFile(PW_ZIP) as z:
        keep = [n for n in z.namelist()
                if n == 'plantwild/trainval.txt'
                or (n.startswith('plantwild/images/') and n.split('/')[2].endswith(' leaf')
                    and n.split('/')[2][:-5] in PLANTS)]
        z.extractall(f'{WORK}/data', members=keep)
print(PLANTWILD, len(glob.glob(f'{PLANTWILD}/images/*')), 'healthy leaf folders')
"""),
    md("## Fruit and leaf datasets (attached inputs, or kagglehub)"),
    code("""
def dataset_root(slug):
    name = slug.split('/')[1]
    for pat in (f'/kaggle/input/{name}', f'/kaggle/input/*/{name}', f'/kaggle/input/*/*/{name}', f'/kaggle/input/*/*/*/{name}'):
        hits = [p for p in glob.glob(pat) if os.path.isdir(p)]
        if hits:
            return hits[0]
    import kagglehub
    return kagglehub.dataset_download(slug)

FRUITS360 = dataset_root('moltean/fruits')
FRESH = dataset_root('raghavrpotdar/fresh-and-stale-images-of-fruits-and-vegetables')
FRUITNET = dataset_root('shashwatwork/fruitnet-indian-fruits-dataset-with-quality')
MPD = dataset_root('samareshkumar/multipleplantdiseases')
print(FRUITS360, FRESH, FRUITNET, MPD, sep='\\n')
"""),
    md("""
## Photo lists, and a check of the folder name -> plant mapping

Read the mapping: every fruit folder must point to the right plant ("other" = not one of the 34).
"""),
    code("""
from collections import defaultdict
from agricl.data.healthy import fruit_plant
from agricl.train_plant_check import PlantCheckConfig, prepare

cfg = PlantCheckConfig(
    out_dir=OUT, plantseg_root=DATA, plantwild_root=PLANTWILD, fruits360_root=FRUITS360,
    fresh_root=FRESH, fruitnet_root=FRUITNET, mpd_root=MPD, cache_dir=f'{WORK}/plant-check-cache',
    batch_size=BATCH, epochs=1 if SMOKE_TEST else EPOCHS, limit=30 if SMOKE_TEST else 0,
)
mapping = defaultdict(set)
for root in (FRUITS360, FRESH, FRUITNET):
    for d in glob.glob(f'{root}/**/', recursive=True):
        name = os.path.basename(os.path.normpath(d))
        if glob.glob(os.path.join(glob.escape(d), '*.jpg')) or glob.glob(os.path.join(glob.escape(d), '*.png')):
            mapping[str(fruit_plant(name))].add(name)
for plant in sorted(mapping):
    names = sorted(mapping[plant])
    print(f'{plant:12s} {len(names):3d} folders: {", ".join(names[:12])}{" ..." if len(names) > 12 else ""}')

# Healthy and diseased photos per plant, before the smoke-test limit (file lists only)
from collections import Counter
from agricl.plant_check import PLANTS
from agricl.train_plant_check import apply_limit, list_photos
full = list_photos(cfg)
h = Counter(it.plant for it in full if it.healthy)
d = Counter(it.plant for it in full if not it.healthy)
for p in PLANTS:
    print(f'{p:12s} healthy {h[p]:5d}  diseased {d[p]:5d}')
print('plants with healthy photos:', sum(h[p] > 0 for p in PLANTS), 'of', len(PLANTS),
      '| none:', [p for p in PLANTS if h[p] == 0])

splits = prepare(cfg, apply_limit(full, cfg))   # reuse the list: no second pass over the files
print({k: len(v) for k, v in splits.items()})
"""),
    md("## Training examples (Fruits-360 photos are pasted onto new backgrounds)"),
    code("""
import random, matplotlib.pyplot as plt, numpy as np
from agricl.train_plant_check import PlantHealthDataset
from agricl.data.lesion_dataset import MEAN, STD

bgs = [it.path for it in splits['train'] if it.source in ('plantseg', 'plantwild')]
ds = PlantHealthDataset(splits['train'], 224, train=True, composite_p=cfg.composite_p, backgrounds=bgs)
by_source = defaultdict(list)
for i, it in enumerate(ds.items):
    by_source[it.source].append(i)
picks = [i for src in sorted(by_source) for i in random.Random(1).sample(by_source[src], min(3, len(by_source[src])))]
fig, axes = plt.subplots(2, (len(picks) + 1) // 2, figsize=(2.6 * ((len(picks) + 1) // 2), 6))
for ax in axes.flat:
    ax.axis('off')
for ax, i in zip(axes.flat, picks):
    b = ds[i]
    img = (b['image'].permute(1, 2, 0).numpy() * STD + MEAN).clip(0, 1)
    it = ds.items[i]
    ax.imshow(img); ax.set_title(f"{it.source}\\n{it.plant}, {'healthy' if it.healthy else 'diseased'}", fontsize=8)
os.makedirs(OUT, exist_ok=True)
plt.tight_layout(); fig.savefig(f'{OUT}/train_examples.png', dpi=100); plt.show()
"""),
    md("## Train (resumes automatically)"),
    code("""
from agricl.train_plant_check import train, final_report, export
model = train(cfg, splits)
"""),
    md("""
## Final evaluation

Per group of test photos:
* `plant_top1`: plant named correctly; `recognised_and_right`: named correctly and confident enough to be used.
* `called_healthy`: share called healthy (should be near 1 for healthy sources, near 0 for PlantSeg).
* `unseen/plantseg`: the three held-out diseases: plant still recognised? still called diseased?
* `other_called_unsupported`: fruit of other plants correctly answered "plant not supported".
"""),
    code("""
results = final_report(cfg, splits)
"""),
    md("## Export to ONNX for the app"),
    code("""
BUNDLE = f'{OUT}/bundle'
export(cfg, BUNDLE)
shutil.make_archive(f'{OUT}/plant_check_bundle', 'zip', BUNDLE)
print(sorted(os.listdir(BUNDLE)))
"""),
    md("## Check with the app's own code (ONNX Runtime, as on the live site)"),
    code("""
import json
from PIL import Image
from agricl.plant_check import PlantChecker

checker = PlantChecker.from_bundle(BUNDLE, {'onnx': 'plant_check.onnx', 'config': 'plant_check.json'})
for src in sorted({it.source for it in splits['test']}):
    items = [it for it in splits['test'] if it.source == src]
    for it in random.Random(0).sample(items, min(3, len(items))):
        c = checker(Image.open(it.path))
        print(f"{src:10s} truth: {it.plant:12s} {'healthy ' if it.healthy else 'diseased'} | "
              f"model: {str(c.plant):12s} {c.confidence:.2f} healthy p={c.healthy_probability:.2f}")
"""),
    md("""
## Next
* Smoke test passed? Set `SMOKE_TEST = False` and *Save Version* (GPU).
* The app needs `bundle/plant_check.onnx` and `bundle/plant_check.json` (also zipped as
  `plant_check_bundle.zip` in the *Output* tab). Put both in `deploy/edge_bundle/` and add
  `"plant_check": {"onnx": "plant_check.onnx", "config": "plant_check.json"}` to `edge_bundle.json`.
* `results.json` holds the numbers for the documents.
"""),
])

# ------------------------------------------------- 10: lesion model, second training
write("10_lesion_model_v2.ipynb", [
    md("""
# AgriCL-Net, step 10: better lesion model (second training)

The lesion model of notebook 01 reaches Dice 0.758 on seen and 0.751 on unseen diseases. It is weakest on
**small and scattered spots**, and it marks parts of **healthy** leaves and fruit. This notebook trains it further:

| | Notebook 01 | This notebook |
| --- | --- | --- |
| Input size | 352 px | 512 px |
| Start | plain SAM2 encoder | notebook 01's `best.pt` |
| Small-lesion photos | as often as the others | more often |
| Healthy photos | none | 1 in 5, with an empty mask |
| Loss | weighted BCE + IoU | the same, plus Dice |
| Zoom | none | half of the photos zoomed in on a lesion |
| Saved weights | one moment | running average |
| Final cut-off | 0.5 | also: best value on validation photos, mirrored copies averaged |

The three held-out diseases stay out of training and model selection. At the end the **old and the new model are
scored on the same test photos**. Healthy photos are reported separately and never counted in a Dice average.

It trains on **our own combined dataset** (notebook 11): PlantSeg's marked photos without the copies of test photos,
plus healthy photos from the other sources. Notebook 01 did train on those copies, so its own score is slightly
flattered on them; the comparison below also gives the scores without them.

**Needs:** GPU T4 x2, Internet on, and *File > Add input > Notebook Output*: **notebook 01** and **notebook 11**.
Run once with `SMOKE_TEST = True`; it prints how long the real run will take.
"""),
    md("## Settings"),
    code("""
SIZE = 'l'
IMG_SIZE = 512      # must be a multiple of 32
BATCH = 8           # split over both GPUs; the model check halves it if memory runs out
EPOCHS = 20
MAX_HOURS = 8.0     # stops cleanly after the epoch that passes this (Kaggle sessions end at 12 hours)
SMOKE_TEST = True   # True: 40 photos per split, 10 short epochs. Set False for the real run.
"""),
    *BASE_SETUP[:-2],
    *SAM2_SETUP,
    code("""
!pip -q install timm
V1 = f"{DRIVE}/runs/lesion_sam2unet_{SIZE}_352/best.pt"
assert os.path.exists(V1), 'attach the output of notebook 01 (File > Add input > Notebook Output)'
RUN = f'lesion_v2_{SIZE}_{IMG_SIZE}' + ('_smoke' if SMOKE_TEST else '')
OUT = f'{DRIVE}/runs/{RUN}'
print('results ->', OUT)
"""),
    md("## Our combined dataset (notebook 11), and smaller copies of the training photos"),
    code("""
import zipfile
from concurrent.futures import ThreadPoolExecutor
from agricl.data.combined import copied_photos, lesion_splits
from agricl.data.plantseg import resized_copy
from agricl.train_lesion_v2 import V2Config, load_model, score_fresh, total_loss, train_in_parts

DATA = f'{WORK}/data/agricl_dataset'
if not os.path.exists(f'{DATA}/dataset.csv'):
    found = sorted(glob.glob('/kaggle/input/**/agricl_dataset.zip', recursive=True))
    assert found, 'attach the output of notebook 11 (File > Add input > Notebook Output)'
    with zipfile.ZipFile(found[0]) as z:
        z.extractall(DATA)

cfg = V2Config(
    data_root=DATA, out_dir=OUT, repo_dir=SAM2UNET, size=SIZE, checkpoint=CKPT, warm_start=V1,
    img_size=IMG_SIZE, batch_size=BATCH, epochs=10 if SMOKE_TEST else EPOCHS, max_hours=MAX_HOURS,
    limit=40 if SMOKE_TEST else 0, workers=os.cpu_count())
FULL_TRAIN = len(lesion_splits(DATA)['train'])
splits = lesion_splits(DATA, limit=cfg.limit)
parts = [splits['train'][i::8] for i in range(8)]   # training photos only: test photos keep their full size
with ThreadPoolExecutor(8) as ex:
    splits['train'] = [r for part in ex.map(lambda p: resized_copy(p, f'{WORK}/train-1024', 1024), parts) for r in part]
print({k: len(v) for k, v in splits.items()}, '| marked training photos in the real run:', FULL_TRAIN)
"""),
    md("## Model check: real steps at full size (memory, and how long the real run will take)"),
    code("""
import gc, time, torch
def try_batch(b):
    m = load_model(cfg, V1).cuda().train()
    net = torch.nn.DataParallel(m) if torch.cuda.device_count() > 1 else m
    params = [p for p in m.parameters() if p.requires_grad]
    x = torch.randn(b, 3, IMG_SIZE, IMG_SIZE, device='cuda')
    y = (torch.rand(b, 1, IMG_SIZE, IMG_SIZE, device='cuda') > 0.8).float()
    for i in range(12):
        if i == 2:
            torch.cuda.synchronize(); t0 = time.time()
        with torch.autocast('cuda', dtype=torch.float16):
            outs = net(x)
        torch.autograd.grad(total_loss(outs, y), params)   # memory and time only, no weight changes
    torch.cuda.synchronize()
    return (time.time() - t0) / 10

while True:
    try:
        sec = try_batch(BATCH)
        break
    except torch.cuda.OutOfMemoryError:
        print('batch', BATCH, 'does not fit')
    assert BATCH > 1, 'not enough GPU memory'
    BATCH //= 2
    gc.collect(); torch.cuda.empty_cache()
cfg.batch_size = BATCH
steps = round(FULL_TRAIN / 0.8) // BATCH
print('batch:', BATCH, '| GPUs:', torch.cuda.device_count(), '| peak memory GB:',
      [round(torch.cuda.max_memory_allocated(i) / 2**30, 1) for i in range(torch.cuda.device_count())])
print(f'{sec:.2f} s per step x {steps} steps = {sec * steps / 60:.0f} min per epoch, '
      f'{sec * steps * EPOCHS / 3600:.1f} hours for {EPOCHS} epochs (without validation)')
torch.cuda.empty_cache()
"""),
    md("""
## Train (resumes automatically)

Every 3 epochs run in a fresh process, so memory cannot fill up over the hours. To continue a run that was stopped,
attach **this notebook's own output** as well (*File > Add input > Notebook Output*).
"""),
    code("""
import json
gc.collect(); torch.cuda.empty_cache()
train_in_parts(cfg, splits)
hist = json.load(open(f'{OUT}/history.json'))[1:]
print('train loss:', [round(h['train_loss'], 2) for h in hist], '| skipped steps:', [h['skipped_steps'] for h in hist])
if SMOKE_TEST:   # measured with real photos, so it includes loading them
    sec = sorted(h['seconds_per_step'] for h in hist[1:])[len(hist[1:]) // 2]
    print(f'real run: {sec:.2f} s per step x {steps} steps x {EPOCHS} epochs = {sec * steps * EPOCHS / 3600:.1f} hours of training')
"""),
    md("""
## Old model against new model, on the same test photos

* `_no_copies` leaves out test photos that had a copy in PlantSeg's training part (the old model trained on those).
* `mean_dice` is the number in all our documents: lesion pixels only, averaged over the photos.
* `pooled_dice` counts all pixels together; `with_background` also averages in the easy background, as papers
  that average over classes do. Always name which one is quoted.
* `by_lesion_size`: Dice for photos whose lesions cover 0-5%, 5-15%, 15-30% and 30-100% of the photo.
* `healthy_test`: how much of a healthy photo is wrongly marked (best: 0).
"""),
    code("""
copied = copied_photos(DATA)   # both models get the same extra steps (mirrored copies, own cut-off): a fair comparison
score_fresh(cfg, splits, 'v1_352', V1, 352, copied)
results = score_fresh(cfg, splits, 'v2_512', f'{OUT}/best.pt', IMG_SIZE, copied)
for split in ('test_seen', 'test_seen_no_copies', 'unseen', 'unseen_no_copies'):
    if not results['v2_512'].get(split, {}).get('images'):
        continue
    print(f"{split:20s} with mirrored copies and the chosen cut-off: {results['v1_352_flips'][split]['mean_dice']:.3f} -> "
          f"{results['v2_512_flips'][split]['mean_dice']:.3f}")
    old, new = results['v1_352'][split], results['v2_512'][split]
    print(f"{split:20s} mean Dice {old['mean_dice']:.3f} -> {new['mean_dice']:.3f} | pooled {old['pooled_dice']:.3f} -> "
          f"{new['pooled_dice']:.3f} | with background {old['with_background']:.3f} -> {new['with_background']:.3f}")
    for g in new['by_lesion_size']:
        o, n = old['by_lesion_size'][g], new['by_lesion_size'][g]
        print(f"   lesion {g:8s} n={n['images']:4d}  {o['mean_dice']:.3f} -> {n['mean_dice']:.3f}")
o, n = results['v1_352']['healthy_test'], results['v2_512']['healthy_test']
print(f"healthy photos wrongly marked: {o['mean_marked_percent']:.1f}% -> {n['mean_marked_percent']:.1f}% of the photo")
"""),
    md("## Training curve and examples"),
    code("""
import json, matplotlib.pyplot as plt, numpy as np
from agricl.data.plantseg import load_image, load_lesion_mask
from agricl.train_lesion import predict_mask
hist = json.load(open(f'{OUT}/history.json'))
plt.figure(figsize=(5, 3)); plt.plot([h['epoch'] for h in hist], [h['val_mean_dice'] for h in hist], marker='o')
plt.title('validation Dice (epoch 0 = old model at 512 px)'); plt.xlabel('epoch'); plt.savefig(f'{OUT}/val_dice.png', dpi=100); plt.show()
new = load_model(cfg, f'{OUT}/best.pt').cuda().eval()
old = load_model(cfg, V1).cuda().eval()
small = sorted(splits['test_seen'], key=lambda r: r.lesion_ratio)[:4]
fig, ax = plt.subplots(len(small), 4, figsize=(12, 3 * len(small)))
for row, r in zip(np.atleast_2d(ax), small):
    img = load_image(r)
    for a, im, t in zip(row, (img, load_lesion_mask(r), predict_mask(old, img, 352, 'cuda'), predict_mask(new, img, IMG_SIZE, 'cuda')),
                        (r.disease, 'true lesion', 'old model', 'new model')):
        a.imshow(im, cmap=None if t == r.disease else 'gray'); a.set_title(t, fontsize=9); a.axis('off')
plt.tight_layout(); plt.savefig(f'{OUT}/examples.png', dpi=100); plt.show()
"""),
    md("""
## Next
* Smoke test passed and the time is fine? Set `SMOKE_TEST = False` and *Save Version* (GPU T4 x2).
* `runs/lesion_v2_l_512/best.pt` is the new model and `results.json` holds the comparison.
* The live app uses the small LinkNet model. It only improves after the student is distilled again from this model
  (notebook 06).
"""),
])

# ------------------------------------------------- 11: our own combined dataset
write("11_combined_dataset.ipynb", [
    md("""
# AgriCL-Net, step 11: our own combined dataset

Takes the photos and fields we need from seven public datasets and writes **one dataset**: one folder of photos and
one table (`dataset.csv`) with the same fields for every photo.

| Source | What we take | Marked disease area |
| --- | --- | --- |
| PlantSeg v7 | diseased leaves and fruit, 34 plants | yes |
| PDSNets | 240 photos of the three held-out diseases, testing only | yes, and the leaf |
| PlantWild v1 | healthy leaves | healthy: nothing to mark |
| Fruits-360 | healthy fruit and vegetables | healthy: nothing to mark |
| Fresh and Stale Images | fresh fruit and vegetables | healthy: nothing to mark |
| FruitNet | good-quality fruit | healthy: nothing to mark |
| Multiple Plant Diseases | healthy and diseased leaves of 5 crops | healthy ones only |

**Fields:** photo, mask, leaf mask, plant, disease, healthy or diseased, lesion marks (yes / healthy / no), lesion
percent, split, source, original file, link, licence, size.

**Cleaning:** unreadable files are left out, the number of photos per plant is limited so no source crowds out the
rest, and copies of the same photo are removed. Test photos and the three held-out diseases always stay out of training.

**Needs:** Internet on, **no GPU**. Attach with *File > Add input*: `moltean/fruits`,
`raghavrpotdar/fresh-and-stale-images-of-fruits-and-vegetables`,
`shashwatwork/fruitnet-indian-fruits-dataset-with-quality`, `samareshkumar/multipleplantdiseases`,
`alexzcheny/testdataset`. Keep this notebook **private**: PlantWild's licence does not allow sharing changed copies.
"""),
    md("## Settings"),
    code("""
SMOKE_TEST = True   # True: 40 photos per source and split. Set False for the whole dataset.
"""),
    *BASE_SETUP[2:],
    md("## PlantWild v1: healthy leaves only"),
    code("""
import zipfile
from agricl.plant_check import PLANTS
PW_ZIP = f'{CACHE}/plantwild.zip'
if not os.path.exists(PW_ZIP):
    !wget -q --show-progress -O "{PW_ZIP}" "https://huggingface.co/datasets/uqtwei2/PlantWild/resolve/main/plantwild.zip"
PLANTWILD = f'{WORK}/data/plantwild'
if not os.path.exists(f'{PLANTWILD}/trainval.txt'):
    with zipfile.ZipFile(PW_ZIP) as z:
        keep = [n for n in z.namelist()
                if n == 'plantwild/trainval.txt'
                or (n.startswith('plantwild/images/') and n.split('/')[2].endswith(' leaf')
                    and n.split('/')[2][:-5] in PLANTS)]
        z.extractall(f'{WORK}/data', members=keep)
print(PLANTWILD, len(glob.glob(f'{PLANTWILD}/images/*')), 'healthy leaf folders')
"""),
    md("## Collect the photos"),
    code("""
import random
from collections import Counter, defaultdict
from agricl.data import pdsnets
from agricl.data.combined import build, item_photos, load_rows, pdsnets_photos, plantseg_photos
from agricl.train_plant_check import PlantCheckConfig, list_photos

def dataset_root(slug):
    name = slug.split('/')[1]
    for pat in (f'/kaggle/input/{name}', f'/kaggle/input/*/{name}', f'/kaggle/input/*/*/{name}', f'/kaggle/input/*/*/*/{name}'):
        hits = [p for p in glob.glob(pat) if os.path.isdir(p)]
        if hits:
            return hits[0]
    import kagglehub
    return kagglehub.dataset_download(slug)

listing = PlantCheckConfig(   # the same photos per plant as the plant and health check
    out_dir='', plantseg_root=DATA, plantwild_root=PLANTWILD, fruits360_root=dataset_root('moltean/fruits'),
    fresh_root=dataset_root('raghavrpotdar/fresh-and-stale-images-of-fruits-and-vegetables'),
    fruitnet_root=dataset_root('shashwatwork/fruitnet-indian-fruits-dataset-with-quality'),
    mpd_root=dataset_root('samareshkumar/multipleplantdiseases'))
photos = (plantseg_photos(DATA) + pdsnets_photos(pdsnets.find_root(dataset_root('alexzcheny/testdataset')))
          + item_photos(list_photos(listing)))
print('collected:', dict(Counter(p.source for p in photos)))
assert len({p.source for p in photos}) == 7, 'a source is missing'
if SMOKE_TEST:
    groups = defaultdict(list)
    for p in photos:
        groups[p.source, p.split].append(p)
    photos = [p for g in groups.values() for p in random.Random(0).sample(g, min(40, len(g)))]
"""),
    md("## Build: remove copies, write the photos, masks and the table"),
    code("""
import json, shutil
ROOT = f'{WORK}/agricl_dataset'
shutil.rmtree(ROOT, ignore_errors=True)
summary = build(photos, ROOT, max_side=1024, workers=8)
print(json.dumps(summary, indent=1))
"""),
    md("## Check: examples from every source, and the mask on top"),
    code("""
import matplotlib.pyplot as plt, numpy as np
from PIL import Image
rows = load_rows(ROOT)
assert len(os.listdir(f'{ROOT}/images')) == len(rows)
sources = sorted({r['source'] for r in rows})
fig, axes = plt.subplots(len(sources), 6, figsize=(15, 2.7 * len(sources)))
for line, src in zip(axes, sources):
    mine = [r for r in rows if r['source'] == src]
    for ax in line: ax.axis('off')
    for ax, r in zip(line, random.Random(1).sample(mine, min(6, len(mine)))):
        img = np.asarray(Image.open(f"{ROOT}/{r['image']}").convert('RGB')).copy()
        if r['mask']:
            m = np.asarray(Image.open(f"{ROOT}/{r['mask']}")) > 0
            img[m] = img[m] // 2 + np.array([127, 0, 0], np.uint8)
        ax.imshow(img); ax.set_title(f"{src} {r['split']}\\n{r['plant']}, {r['disease'] or 'healthy'}"[:60], fontsize=7)
plt.tight_layout(); plt.savefig(f'{ROOT}/examples.png', dpi=100); plt.show()
"""),
    md("## Save as one file"),
    code("""
OUT = f'{DRIVE}/dataset' + ('_smoke' if SMOKE_TEST else '')
os.makedirs(OUT, exist_ok=True)
with zipfile.ZipFile(f'{OUT}/agricl_dataset.zip', 'w', zipfile.ZIP_STORED) as z:   # photos are already compressed
    for folder, _, files in os.walk(ROOT):
        for f in files:
            path = os.path.join(folder, f)
            z.write(path, os.path.relpath(path, ROOT))
for f in ('dataset.csv', 'summary.json', 'examples.png'):
    shutil.copy(f'{ROOT}/{f}', OUT)
print(OUT, round(os.path.getsize(f'{OUT}/agricl_dataset.zip') / 2**30, 2), 'GB')
"""),
    md("""
## Next
* Smoke test passed? Set `SMOKE_TEST = False` and *Save Version* (no GPU needed).
* Attach this notebook's output to notebook 10 to train the lesion model on the combined dataset.
"""),
])


# ================================================================ 12
write("12_pdsnets_fair_test.ipynb", [
    md("""
# AgriCL-Net, step 12: a fair test against base paper 1 (PDSNets)

PDSNets (Zhao et al., Agriculture 2025, 15, 583) reports F1 (the same formula as Dice) for background, healthy leaf
and disease spots on 240 field photos of three diseases. Here our big model takes **the same test**: the same photos,
one disease at a time, 60% drawn for training and 40% for testing, 640 px, three classes.

| Model | What it is |
| --- | --- |
| `linknet` | the paper's baseline with the paper's recipe (checks that our test is as hard as theirs) |
| `linknet_pre` | the same, starting from ImageNet weights (a stronger rival) |
| `ours` | SAM2-UNet from notebook 10, with a full-size head for spots of a few pixels |

**Rules, fixed before any test photo was scored**
* The paper does not name its test photos, so there are 3 random draws, the same for every model. The mean counts.
* Always the weights after the last epoch. The test photos never choose an epoch, a cut-off or a setting.
* The short test (`SMOKE_TEST = True`) only scores part of the *training* photos.
* The main number is `plain`; `mirrored` (average over mirrored copies) is shown next to it.

These three diseases are our "unseen" ones, so the models trained here must never be used for our unseen-disease
results or in the app.

**Needs:** GPU T4 x2, Internet on, and *File > Add input > Notebook Output*: **notebook 10**. The photos
(alexzcheny/testdataset, CC BY-NC 4.0) are fetched by the notebook if they are not attached.
"""),
    md("## Settings"),
    code("""
SIZE = 'l'
SMOKE_TEST = True      # True: one draw, a few epochs, scored on training photos only. Set False for the real run.
SEEDS = [0, 1, 2]
MODELS = ['linknet', 'linknet_pre', 'ours']
OUR_EPOCHS = 100       # the two LinkNets use the paper's 200
SKIP_FILES = ('last.pt', '*_rows.json')
"""),
    *BASE_SETUP[:4],
    *SAM2_SETUP,
    md("## PDSNets photos"),
    code("""
!pip -q install timm
import glob, json
from collections import Counter
from agricl.data.pdsnets import find_root, load_records
from agricl.train_pdsnets import OURS, PdsConfig, print_table, run_all, split_records, table

if ON_KAGGLE and glob.glob('/kaggle/input/**/*_label.png', recursive=True):
    PDS = find_root('/kaggle/input')
else:
    import kagglehub
    PDS = find_root(kagglehub.dataset_download('alexzcheny/testdataset'))
records = load_records(PDS)
counts = Counter(r.disease for r in records)
print(PDS, dict(counts))
assert len(counts) == 3 and set(counts.values()) == {80}, 'expected 80 photos of each of the 3 diseases'

V2 = f'{DRIVE}/runs/lesion_v2_{SIZE}_512/best.pt'
assert os.path.exists(V2), 'attach the output of notebook 10 (File > Add input > Notebook Output)'
OUT = f'{DRIVE}/runs/pdsnets_fair' + ('_smoke' if SMOKE_TEST else '')
print('results ->', OUT)
"""),
    md("""
## Train and score

Each training runs in its own process, one per GPU. Finished trainings are kept, so a stopped run continues when this
notebook's own output is attached.
"""),
    code("""
import time, torch
def configs(seeds, dev, epochs=None):
    out = []
    for model in reversed(MODELS):      # ours first: it takes longest
        for seed in seeds:
            for disease in sorted(counts):
                extra = dict(OURS, epochs=OUR_EPOCHS, repo_dir=SAM2UNET, size=SIZE, checkpoint=CKPT, warm_start=V2) if model == 'ours' else {}
                c = PdsConfig(data_root=str(PDS), out_dir=OUT, model=model, disease=disease, seed=seed, dev=dev, **extra)
                if epochs:
                    c.epochs = epochs[model == 'ours']
                out.append(c)
    return out

GPUS = torch.cuda.device_count()
cfgs = configs([0], True, epochs=(40, 20)) if SMOKE_TEST else configs(SEEDS, False)
for d in sorted(counts):
    tr, te = split_records([r for r in records if r.disease == d], 0, SMOKE_TEST)
    print(d, '| train', len(tr), '| scored', len(te), '| first scored:', [r.image.name for r in te[:4]])
t0 = time.time()
failed = run_all(cfgs, GPUS)
print(f'{len(cfgs)} trainings, {(time.time() - t0) / 60:.0f} min on {GPUS} GPUs, failed: {failed}')

if SMOKE_TEST:      # time for the real run, from the seconds per photo measured here
    need = 0.0
    for c in cfgs:
        r = json.load(open(f'{OUT}/{c.name}.json'))
        need += r['minutes'] / c.epochs * (OUR_EPOCHS if c.model == 'ours' else 200) * 48 / r['train_photos'] * len(SEEDS)
    print(f'real run: about {need / GPUS / 60:.1f} hours')
"""),
    md("""
## Result

The rows marked *(paper)* are copied from Table 2 of the paper. The others are the mean over the diseases and then over
the draws, with all pixels of a test part counted together, in percent.
"""),
    code("""
res = table(OUT, dev=SMOKE_TEST)
if SMOKE_TEST:
    print('SHORT TEST: few epochs, scored on training photos that were left out. Not a result.')
print_table(res)
json.dump(res, open(f'{OUT}/summary_table.json', 'w'), indent=2)
assert not failed, f'these trainings failed: {failed}'
"""),
    md("## Examples (draw 0)"),
    code("""
import matplotlib.pyplot as plt, numpy as np
from PIL import Image
from agricl.data.pdsnets import load_image, load_label
fig, ax = plt.subplots(len(counts), 4, figsize=(13, 3.3 * len(counts)), squeeze=False)
for row, d in zip(ax, sorted(counts)):
    _, te = split_records([r for r in records if r.disease == d], 0, SMOKE_TEST)
    label = load_label(te[0])
    tag = f"{d.replace(' ', '_')}_0" + ('_dev' if SMOKE_TEST else '') + f'_{te[0].image.stem}.png'
    shots = [(d, load_image(te[0], label.shape[::-1])), ('true label', label * 127),
             ('LinkNet', Image.open(f'{OUT}/linknet_{tag}')), ('ours', Image.open(f'{OUT}/ours_{tag}'))]
    for a, (t, im) in zip(row, shots):
        a.imshow(im, cmap=None if t == d else 'gray', vmin=0, vmax=255); a.set_title(t, fontsize=10); a.axis('off')
plt.tight_layout(); fig.savefig(f'{OUT}/examples.png', dpi=110); plt.show()
"""),
    md("""
## How to read it
* `linknet` close to *LinkNet (paper)*, 86.19 on spots, means our test is about as hard as theirs. If it is clearly
  higher or lower, compare `ours` with our own `linknet` rows, not with the paper's numbers.
* We may say that we beat the paper only if `ours` is above both its number and our own LinkNet runs.
"""),
])


# ================================================================ 13
write("13_tomato_accuracy_test.ipynb", [
    md("""
# AgriCL-Net, step 13: tomato accuracy test against base paper 3 (PlantKD-CLNet)

PlantKD-CLNet (Shruthi et al., 2026) names 10 tomato classes with **97.0%** accuracy (5-fold cross-validation) and a
**3.7 MB** model. The paper does not say where its photos come from, so this is a **similar** test, not the identical
one: the public set kaustubhb999/tomatoleaf has the same ten classes and nearly the same size (11,000 photos, theirs
10,946).

| Model | What it is |
| --- | --- |
| `mobilenetv2` | the paper's teacher network, plain training (shows how hard our test is) |
| `swin` | our big disease model |
| `large` | MobileNetV3-Large taught by `swin`: the design in our live app |
| `small` | MobileNetV3-Small taught by `swin`: smaller than the paper's model |
| `large_steps`, `small_steps` | the same, but the classes arrive in four phases, as in the paper |

**Two kinds of folds**
* `random`: photos dealt out one by one. Compare this with the paper's 97.0.
* `leaf`: all photos and copies of one leaf stay on one side. This is the stricter and more honest number, because the
  set has several photos of most leaves (list: rajandasguptaml/tomato-leaf-shared-leaves-and-augmented-copies).

**Rules, fixed before any test photo was scored:** 80% training, 10% validation, 10% test, 5 folds; always the weights
after the last epoch; the short test only scores validation photos. All models start from ImageNet weights only.

**Needs:** GPU T4 x2 and Internet on. Attach both datasets first (*Add Input*): kaustubhb999/tomatoleaf and the leaf list above. PlantVillage photos: CC BY-SA 3.0.
"""),
    md("## Settings"),
    code("""
SMOKE_TEST = True      # True: one fold, a few epochs, scored on validation photos. Set False for the real run.
FOLDS = [0, 1, 2, 3, 4]
"""),
    *BASE_SETUP[:4],
    md("## Photos"),
    code("""
!pip -q install timm
import json, kagglehub
from agricl.train_tomato import TomatoConfig, prepare, print_table, read_list, table
from agricl.train_pdsnets import run_all

PHOTOS = kagglehub.dataset_download('kaustubhb999/tomatoleaf')
LIST = kagglehub.dataset_download('rajandasguptaml/tomato-leaf-shared-leaves-and-augmented-copies')
rows = read_list(f'{LIST}/tomato_images.csv', PHOTOS)
DATA = f'{WORK}/tomato.npz'
info = prepare(rows, DATA)
print(json.dumps(info, indent=1))
assert info['photos'] == 11000 and set(info['classes'].values()) == {1100}, 'expected 1,100 photos of each of 10 classes'
OUT = f'{DRIVE}/runs/tomato' + ('_smoke' if SMOKE_TEST else '')
"""),
    md("## Train and score\n\nOne process per fold, one per GPU. Finished folds are kept."),
    code("""
import time, torch
GPUS = torch.cuda.device_count()
if SMOKE_TEST:
    cfgs = [TomatoConfig(DATA, OUT, split=s, dev=True, epochs=4, swin_epochs=2, step_epochs=2) for s in ('leaf', 'random')]
else:
    cfgs = [TomatoConfig(DATA, OUT, split=s, fold=k) for k in FOLDS for s in ('random', 'leaf')]
t0 = time.time()
failed = run_all(cfgs, GPUS, module='agricl.train_tomato')
print(f'{len(cfgs)} folds, {(time.time() - t0) / 60:.0f} min on {GPUS} GPUs, failed: {failed}')

if SMOKE_TEST and not failed:      # time for the real run, from the minutes measured here
    need = 0.0
    full, short = TomatoConfig(DATA, OUT), cfgs[0]
    for c in cfgs:
        for m, r in json.load(open(f'{OUT}/{c.name}.json'))['models'].items():
            a, b = (full.swin_epochs, short.swin_epochs) if m == 'swin' else (full.epochs, short.epochs)
            need += r['minutes'] * a / b * len(FOLDS)
    print(f'real run: at most about {need / GPUS / 60:.1f} hours')
"""),
    md("## Result (mean of the folds, in percent)"),
    code("""
res = table(OUT, dev=SMOKE_TEST)
if SMOKE_TEST:
    print('SHORT TEST: few epochs, scored on validation photos. Not a result.')
print_table(res)
for split, s in res.items():
    print(f'\\n{split} folds, accuracy per class')
    for c in s['models']['swin']['by_class']:
        print(f'  {c:48s}' + '  '.join(f"{m} {e['by_class'][c]:.1f}" for m, e in s['models'].items()))
json.dump(res, open(f'{OUT}/summary_table.json', 'w'), indent=2)
assert not failed, f'these folds failed: {failed}'
"""),
    md("""
## How to read it
* We may say that we beat 97.0% only for a model above it in the `random` table, and we must say that the photos are a
  similar public set. Always give the `leaf` number next to it.
* If `mobilenetv2` is already far above the paper's 95.8, our test is easier than theirs. Say so.
* These are studio photos of single leaves. The accuracy does not carry over to field photos.
"""),
])


# ================================================================ 14
write("14_stronger_disease_model.ipynb", [
    md("""
# AgriCL-Net, step 14: a stronger disease model, against base paper 2 (PlantHealthNet)

PlantHealthNet (Iqbal, IEEE Access, 2025) names 115 PlantSeg diseases with **85.6%** top-1 accuracy and reports a
**Dice of 94.7** for marking the diseased area inside a box. Ours so far: 78.9% and 75.8.

**Two things that must be compared fairly**
* The paper's model sees the **whole photo**. Our 78.9% was measured on a crop around the true lesions. So every model
  is scored on the whole photo (`whole`), on a crop around what our own lesion model finds (`own`), on both together
  (`both`) and on the true crop (`true`).
* The paper marks the disease **inside a box**. Ours searches the whole photo. Here our lesion model is also scored
  inside boxes. `fill_box` and `fill_boxes` use no model at all: they show how much Dice the true box gives away.

| Job | Network | Diseases | Training photos |
| --- | --- | --- | --- |
| `old` | Swin-T, 224 px, notebook 03 | 112 | PlantSeg |
| `control` | Swin-T, 224 px, plain training on whole photos | 115 | PlantSeg |
| `fair` | Swin-B, 384 px | 115 | PlantSeg |
| `main` | Swin-B, 384 px | 112 | PlantSeg and diseased PlantWild photos |

`control` and `fair` learn the three held-out diseases, so they must never be used in the app or for unseen-disease
results. Copies of test and validation photos are kept out of all training.

**Rules, fixed before any test photo was scored:** weights after the last epoch, no choice made on test photos; the
short test only scores validation photos.

**Needs:** GPU T4 x2, Internet on, and *Add Input > Notebook Output*: **notebooks 03, 10 and 11**. The PlantWild photos
(CC BY-NC-ND 4.0) are fetched by the notebook, used for training only and not saved with the results.
"""),
    md("## Settings"),
    code("""
SIZE = 'l'
SMOKE_TEST = True      # True: a few steps, scored on some validation photos. Set False for the real run.
SKIP_FILES = ('*_rows.json',)
"""),
    *BASE_SETUP[:4],
    *SAM2_SETUP,
    md("## Photos"),
    code("""
!pip -q install timm
import json, time, zipfile, torch
from agricl.data.combined import load_rows
from agricl.models.classifier import SWIN_T, build_classifier
from agricl.train_diseases import CONTROL, MAIN, SWIN_B, DiseaseConfig, plantwild_classes, prepare, print_results
from agricl.train_pdsnets import run_all

V2 = f'{DRIVE}/runs/lesion_v2_{SIZE}_512/best.pt'
OLD = f'{DRIVE}/runs/classifier_swin_tiny_patch4_window7_224/best.pt'
for path, n in ((V2, 10), (OLD, 3)):
    assert os.path.exists(path), f'attach the output of notebook {n} (Add Input > Notebook Output)'

SET = f'{WORK}/data/agricl_dataset'
if not os.path.exists(f'{SET}/dataset.csv'):
    found = sorted(glob.glob('/kaggle/input/**/agricl_dataset.zip', recursive=True))
    assert found, 'attach the output of notebook 11 (Add Input > Notebook Output)'
    with zipfile.ZipFile(found[0]) as z:
        z.extractall(SET)

PW_ZIP = f'{CACHE}/plantwild.zip'
if not os.path.exists(PW_ZIP):
    !wget -q -O "{PW_ZIP}" "https://huggingface.co/datasets/uqtwei2/PlantWild/resolve/main/plantwild.zip"
diseases = sorted({r['disease'] for r in load_rows(SET) if r['source'] == 'plantseg'})
with zipfile.ZipFile(PW_ZIP) as z:
    names = [n for n in z.namelist() if n.startswith('plantwild/images/') and not n.endswith('/')]
    folders = sorted({n.split('/')[2] for n in names})
    matched = plantwild_classes(folders, diseases)
    z.extractall(f'{WORK}/data', members=[n for n in names if n.split('/')[2] in matched])
print(len(folders), 'PlantWild folders,', len(matched), 'used')
print('not used:', [f for f in folders if f not in matched and not f.endswith(' leaf')])

LIST = f'{WORK}/samples.json'
info = prepare(SET, LIST, f'{WORK}/data/plantwild', cache=f'{WORK}/small')
print(json.dumps(info, indent=1))
OUT = f'{DRIVE}/runs/diseases' + ('_smoke' if SMOKE_TEST else '')
print('results ->', OUT)
"""),
    md("""
## Step 1: our lesion model on the test photos

It gives the crops for `own`, and Dice in and without boxes. No training here.
"""),
    code("""
GPUS = max(1, torch.cuda.device_count())
lesion = dict(repo_dir=SAM2UNET, size=SIZE, checkpoint=CKPT, weights=V2, img_size=512)
t0 = time.time()
failed = run_all([DiseaseConfig(LIST, OUT, job='boxes', dev=SMOKE_TEST, shard=k, shards=GPUS, lesion=lesion) for k in range(GPUS)],
                 GPUS, module='agricl.train_diseases')
assert not failed, failed
print(f'{(time.time() - t0) / 60:.0f} min')
"""),
    md("## Step 2: train and score the disease models\n\nOne process per model, one per GPU. Finished models are kept."),
    code("""
for net in (SWIN_T, SWIN_B):      # fetch the ImageNet weights once, before the processes start
    build_classifier(2, net)
full = [DiseaseConfig(LIST, OUT, job='main', **MAIN), DiseaseConfig(LIST, OUT, job='fair'), DiseaseConfig(LIST, OUT, job='control', **CONTROL),
        DiseaseConfig(LIST, OUT, job='old', net=SWIN_T, img_size=224, batch_size=32, weights=OLD)]
cfgs = full
if SMOKE_TEST:
    from dataclasses import replace
    cfgs = [replace(c, dev=True, epochs=2, draws=320, part_epochs=1) for c in full]
t0 = time.time()
failed = run_all(cfgs, GPUS, module='agricl.train_diseases')
print(f'{len(cfgs)} models, {(time.time() - t0) / 60:.0f} min on {GPUS} GPUs, failed: {failed}')

if SMOKE_TEST and not failed:      # time for the real run, from the seconds per photo measured here
    trained = sum(n for k, n in info['parts'].items() if k.startswith('plantseg train'))
    hours = {}
    for c, f in zip(cfgs[:3], full):
        h = json.load(open(f'{OUT}/{c.name}/history.json'))
        hours[f.job] = f.epochs * (f.draws or trained) * h[-1]['seconds'] / 320 / 3600
    print('real run, hours of training per model:', {k: round(v, 2) for k, v in hours.items()})
"""),
    md("## Result"),
    code("""
if SMOKE_TEST:
    print('SHORT TEST: a few steps, scored on some validation photos. Not a result.')
res = print_results(OUT, dev=SMOKE_TEST)
json.dump(res, open(f'{OUT}/summary_table.json', 'w'), indent=1)
assert not failed, f'these models failed: {failed}'
"""),
    code("""
for job in ('fair', 'main'):      # the diseases that are named worst, from the whole photo
    d = res['diseases'].get(job, {}).get('by_disease', {})
    print(job, *(f'  {n}: {100 * a:.0f}% of {k}' for n, (k, a) in sorted(d.items(), key=lambda x: x[1][1])[:20]), sep='\\n')
"""),
    md("""
## How to read it
* We may say that we beat 85.6% only if `fair` is above it in the row **views, whole**. That is the paper's own task.
  `main` uses more photos and 112 diseases, and `true` gets help from the answer: give them only with that remark.
* `control` far above or below 85.6 means that our test is easier or harder than theirs. The paper does not give its
  photo list, so it may not be exactly the same test.
* `photo` and `own_box` get no help. `true_box` and `true_boxes` are told where the disease is. If they are close to
  `fill_box` or `fill_boxes`, the box did most of the work. Never show them without these rows.
"""),
])

# ================================================================ 15
write("15_small_app_models.ipynb", [
    md("""
# AgriCL-Net, step 15: teach the small app models again

The live app runs two small networks from notebook 06. Their teachers have become better since then:

| Task | Student (in the app) | New teacher |
| --- | --- | --- |
| Marking the diseased area | LinkNet-ResNet18 (11.5 M values) | the lesion model of notebook 10, 512 px |
| Naming the disease | MobileNetV3-Large (4.3 M values) | Swin-B of notebook 14, job `main`, 384 px |

**What is new:** diseased PlantWild photos join in (the teacher marks and names them), healthy photos with an empty
mask, the teacher sees the same altered photo as the student, and each student is trained for two input sizes.

**Rules, fixed before any test photo was scored**
* weights after the last epoch, a running average;
* input size, precision (FP32 or INT8) and what the disease model gets to see are chosen on **validation** photos. The
  larger input must be at least 1 point better there, INT8 may cost at most 1 point;
* the live models and the new ones get the same test photos, as ONNX files, with the app's own rules.

`fair` and `control` of notebook 14 know the three held-out diseases and are **not** used here.

**Needs:** GPU T4 x2, Internet on, and *Add Input > Notebook Output*: **notebooks 10, 11 and 14**. The PlantWild photos
(CC BY-NC-ND 4.0) are fetched by the notebook, used for training only and not saved with the results.
"""),
    md("## Settings"),
    code("""
SIZE = 'l'
SMOKE_TEST = True      # True: a few steps, scored on some validation photos. Set False for the real run.
SKIP_FILES = ('*_rows.json', '*_scores.npz', 'boxes_*.json')
"""),
    *BASE_SETUP[:4],
    *SAM2_SETUP,
    md("## Check the code first\n\nAll tests of the project, before any GPU time is spent."),
    code("""
!pip -q install timm onnx onnxruntime pytest
import subprocess, sys
tests = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', 'tests'], cwd=CODE, capture_output=True, text=True,
                       env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
print(tests.stdout[-6000:], tests.stderr[-1500:])
assert tests.returncode == 0, 'some tests failed: nothing was trained'
"""),
    md("## Photos"),
    code("""
import json, time, zipfile, torch
from agricl.data.combined import lesion_splits, load_rows
from agricl.models.classifier import MOBILENET_V3, build_classifier
from agricl.models.linknet import LinkNet18
from agricl.small_eval import LookConfig, choose, live_system, photo_lists, print_report, read_rows, report, write_bundle
from agricl.train_diseases import plantwild_classes, prepare
from agricl.train_pdsnets import run_all
from agricl.train_small import LESION, SmallConfig, export

LESION_TEACHER = f'{DRIVE}/runs/lesion_v2_{SIZE}_512/best.pt'
DISEASE_TEACHER = f'{DRIVE}/runs/diseases/main/final.pt'
for path, n in ((LESION_TEACHER, 10), (DISEASE_TEACHER, 14)):
    assert os.path.exists(path), f'attach the output of notebook {n} (Add Input > Notebook Output)'

SET = f'{WORK}/data/agricl_dataset'
if not os.path.exists(f'{SET}/dataset.csv'):
    found = sorted(glob.glob('/kaggle/input/**/agricl_dataset.zip', recursive=True))
    assert found, 'attach the output of notebook 11 (Add Input > Notebook Output)'
    with zipfile.ZipFile(found[0]) as z:
        z.extractall(SET)

PW_ZIP = f'{CACHE}/plantwild.zip'
if not os.path.exists(PW_ZIP):
    !wget -q -O "{PW_ZIP}" "https://huggingface.co/datasets/uqtwei2/PlantWild/resolve/main/plantwild.zip"
diseases = sorted({r['disease'] for r in load_rows(SET) if r['source'] == 'plantseg'})
with zipfile.ZipFile(PW_ZIP) as z:
    names = [n for n in z.namelist() if n.startswith('plantwild/images/') and not n.endswith('/')]
    matched = plantwild_classes(sorted({n.split('/')[2] for n in names}), diseases)
    z.extractall(f'{WORK}/data', members=[n for n in names if n.split('/')[2] in matched])

LIST, HEALTHY = f'{WORK}/samples.json', f'{WORK}/healthy.json'
info = prepare(SET, LIST, f'{WORK}/data/plantwild', cache=f'{WORK}/small')
print({k: info[k] for k in ('photos', 'unreadable', 'parts')})
splits = lesion_splits(SET)       # the same 500 healthy test photos as in notebook 10
healthy = {k: [str(p) for p in splits[f'healthy_{k}']] for k in ('train', 'val', 'test')}
json.dump(healthy, open(HEALTHY, 'w'))
print('healthy photos:', {k: len(v) for k, v in healthy.items()})

OUT = f'{DRIVE}/runs/small' + ('_smoke' if SMOKE_TEST else '')
SOFT, ONNX = f'{WORK}/soft', f'{OUT}/onnx'
os.makedirs(OUT, exist_ok=True)
GPUS = max(1, torch.cuda.device_count())
short = dict(limit=240, epochs=2, draws=640, part_epochs=1, check_every=1) if SMOKE_TEST else {}
print('results ->', OUT)
"""),
    md("""
## Step 1: the lesion teacher marks every training photo

Cut-off 0.30: the one notebook 10 chose on validation photos. The average over mirrored copies is used.
"""),
    code("""
t0 = time.time()
teacher = dict(repo_dir=SAM2UNET, size=SIZE, checkpoint=CKPT, weights=LESION_TEACHER, img_size=512, threshold=0.30)
limit = {k: v for k, v in short.items() if k == 'limit'}
failed = run_all([SmallConfig(LIST, HEALTHY, OUT, SOFT, job='marks', teacher=teacher, shard=k, shards=GPUS, **limit) for k in range(GPUS)],
                 GPUS, module='agricl.train_small')
assert not failed, failed
print(f'{(time.time() - t0) / 60:.1f} min')
"""),
    md("## Step 2: train the students\n\nOne process per task, each on its own GPU."),
    code("""
build_classifier(2, MOBILENET_V3), LinkNet18()      # fetch the ImageNet weights once, before the processes start
full = [SmallConfig(LIST, HEALTHY, OUT, SOFT, job='disease', teacher=dict(weights=DISEASE_TEACHER)),
        SmallConfig(LIST, HEALTHY, OUT, SOFT, **LESION)]
from dataclasses import replace
cfgs = [replace(c, **short) for c in full]
t0 = time.time()
failed = run_all(cfgs, GPUS, module='agricl.train_small')
print(f'{(time.time() - t0) / 60:.0f} min on {GPUS} GPUs, failed: {failed}')
assert not failed, failed
if SMOKE_TEST:      # time for the real run, from the seconds per photo measured here
    sec = json.load(open(f'{OUT}/marks_0.json'))['seconds_per_photo']
    n = sum(v for k, v in info['parts'].items() if k in ('plantseg train', 'plantwild train'))
    hours = {'marks': n / GPUS * sec / 3600}
    for f in full:
        h = json.load(open(f'{OUT}/{f.name}.json'))['history'][-1]
        hours[f.job] = f.epochs * f.draws * h['seconds'] / 640 / 3600
    print('real run, hours (disease and lesion run side by side):', {k: round(v, 2) for k, v in hours.items()})
"""),
    md("## Step 3: export, and choose on validation photos"),
    code("""
LIVE = f'{CODE}/deploy/edge_bundle'
classes = json.load(open(f'{OUT}/classes.json'))
models = export(OUT, {c.job: c.sizes for c in full}, LIST, ONNX)
val, test = photo_lists(json.load(open(LIST)), healthy, short=SMOKE_TEST)
json.dump(val, open(f'{WORK}/val.json', 'w'))
json.dump(test, open(f'{WORK}/test.json', 'w'))
print(len(val), 'validation photos,', len(test), 'photos to compare on')

CPUS = os.cpu_count() or 2
def look_all(photos, tag, lesion, disease, pairs, plant=''):
    cfgs = [LookConfig(photos, OUT, lesion, disease, pairs, plant, tag, max(1, CPUS // 2), k, 2) for k in range(2)]
    failed = run_all(cfgs, 2, module='agricl.small_eval')
    assert not failed, failed
    return read_rows(OUT, tag)

t0 = time.time()
rows = look_all(f'{WORK}/val.json', 'val', models['lesion'], models['disease'], [[a, b] for a in models['lesion'] for b in models['disease']])
choice = choose(rows, classes)
print(json.dumps(choice, indent=1), f'{(time.time() - t0) / 60:.1f} min')
"""),
    md("## Step 4: the live app's models and the new ones on the same photos"),
    code("""
if SMOKE_TEST:
    print('SHORT TEST: a few steps, scored on some validation photos. Not a result.')
t0 = time.time()
live_lesion, live_disease, live = live_system(LIVE, classes)
rows = look_all(f'{WORK}/test.json', 'test', live_lesion | {'new': models['lesion'][choice['lesion']]},
                live_disease | {'new': models['disease'][choice['disease']]}, [['live', 'live'], ['new', 'new']], LIVE)
new = {k: choice[k] for k in ('view', 'temperature', 'unknown_threshold')} | {'lesion': 'new', 'disease': 'new'}
res = report(rows, {'live': live, 'new': new}, classes)
print_report(res)
json.dump({'choice': choice, 'result': res}, open(f'{OUT}/summary_table.json', 'w'), indent=1)
print(f'{(time.time() - t0) / 60:.1f} min')
"""),
    md("## Size and speed, and the files for the app"),
    code("""
from agricl.data.plantseg import open_photo
from agricl.edge import EdgePredictor, OnnxModel, to_input
from agricl.edge_eval import file_mb, latency_ms

photo = open_photo(test[0]['image'])
speed = []
for name, (file, size, *_) in {'live lesion': live_lesion['live'], 'live disease': live_disease['live'],
                               **{f'lesion {k}': v for k, v in models['lesion'].items()}, **{f'disease {k}': v for k, v in models['disease'].items()}}.items():
    x = to_input(photo, size)
    speed.append({'model': name, 'mb': round(file_mb(file), 1), 'ms_1_thread': round(latency_ms(OnnxModel(file, 1), x), 1),
                  'ms_all_threads': round(latency_ms(OnnxModel(file), x), 1)})
    print(speed[-1])
json.dump(speed, open(f'{OUT}/speed.json', 'w'), indent=1)

bundle = write_bundle(f'{OUT}/edge_bundle', LIVE, choice, models, classes)
d = EdgePredictor(bundle).diagnose(photo)
print('the new files work in the app code:', d.decision.status, d.decision.disease, '| true:', test[0]['disease'])
shutil.make_archive(f'{DRIVE}/agricl_edge_bundle_v2', 'zip', bundle)
print('zip', os.path.getsize(f'{DRIVE}/agricl_edge_bundle_v2.zip') // 2**20, 'MB')
"""),
    md("""
## How to read it
* `live` is what the app does today, `new` is the replacement. Only the same row of both may be compared.
* `true` gets help from the answer. The 71.5% in our documents is this row. What users get is `own` for the live app.
* **What the app would answer** is the row that counts for users: it includes the plant check, the health check and the
  unknown-disease check. For `held_out` any disease name is wrong. For `healthy` the right answer is *healthy*.
* If the new models are not better here, the live app keeps its old ones.
"""),
])
