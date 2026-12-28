# AgriCL-Net

Plant disease diagnosis from a leaf photo: the disease name, where the diseased
area is, how severe it is (Mild / Moderate / Severe) and what to do, with a
classifier that learns new diseases without forgetting old ones.

**Live demo:** https://agricl-net-jpe8otcdn9xz7trhtqrm3g.streamlit.app
(works on a phone; uses the small edge models; uploaded photos are not stored)

Team-6B, Anil Neerukonda Institute of Technology and Sciences, under the
guidance of Mrs. D. Anusha.

## How it works

1. **Quality check:** a blurred, dark or tiny photo gets a request to retake it.
2. **Lesion mask:** SAM2-UNet marks every diseased pixel, with one "lesion" class
   for all diseases, so it also works on diseases it was never trained on.
3. **Leaf mask:** SAM2, prompted from the lesions, outlines the leaf they are on.
4. **Severity:** lesion pixels / leaf pixels × 100; Mild below 20%, Moderate
   20% to 50%, Severe above 50%. Boxes come straight from the lesion mask.
5. **Disease name:** a Swin Transformer looks at a crop around the lesions and
   gives its top three guesses with calibrated confidence.
6. **Decision:** disease identified, unknown disease (low confidence: "consult an
   expert"), uncertain, or no diseased area found.
7. **Advice:** safe general steps by disease type and severity, plus a Grad-CAM
   heatmap of what the classifier looked at.

The classifier learns new diseases in rounds with replay (20 saved images per
old disease, chosen by herding), knowledge distillation and weight aligning.
For devices without a GPU, small student models (MobileNetV3 and
LinkNet-ResNet18) copy larger teachers and run in ONNX Runtime without PyTorch.

The steps above describe the full version. The live app uses the small models:
the leaf comes from a green-colour rule, the disease model looks at the crop and
at the whole photo and averages both, and there is no heatmap. A second
MobileNetV3 names the plant (34 plants) and judges whether it is healthy.

## Results

| What | Result |
| --- | --- |
| Live app, disease name (112 diseases, 1,482 test photos) | 76.3% top-1, 92.8% top-3 (first small models: 72.1%, 90.2%) |
| Live app, lesion Dice, trained vs. held-out diseases | 0.690 vs. 0.729 |
| Live app, area wrongly marked on 500 healthy photos | 2.0% (first small models: 18.7%) |
| Full version, lesion Dice, trained vs. held-out diseases | 0.758 vs. 0.751 |
| Full version, disease name on crops around the true lesions | 78.9% top-1, 93.1% top-3 |
| Stronger disease model (Swin-B, whole photo, all 115 diseases) | 82.7% top-1, 97.8% top-5 (PlantHealthNet reports 85.6%, 96.2%) |
| Large lesion model trained and tested on the PDSNets photos | Dice 91.9 on disease spots (PDSNet reports 86.4) |
| Forgetting after 5 rounds | 4.9% (plain fine-tuning: 77.9%) |
| Severity on PDSNets field photos with true lesions | within 7.0 points (R² 0.81) |
| Full system on PDSNets | 35.9 points off: the lesion model marks whole regions on soybean and wheat |
| Photos of unseen diseases below the confidence limit | 11.8% in the live app, 12.1% in the full version (weak; future work) |
| Random web photos, first small models (`Sample Test 1.pdf`) | 13 of 20 known-disease photos exactly right, 3 more with the right disease on a related plant; healthy leaves not handled |
| Plant and health check, 5,251 held-back photos | plant right 85.3%, healthy or diseased right 95.0% |
| 90 internet photos (`Sample Test 4`) | healthy or diseased judged right 78 of 90; 29 of 46 healthy photos shown as healthy; 33 of 44 diseases named right, 3 wrong names (repeated with the current models; the PDF shows the earlier ones: 34 right, 6 wrong) |
| Edge bundle | 77 MB with the plant check, about 0.3 s per photo on a CPU (full models: 908 MB, about 12 s) |

Project status: about 98% complete. All code is written and tested (182 unit
tests), notebooks 01 to 15 are trained and evaluated, and the app is live.

## Documents

All in `files/new files/`:

| File | What it is |
| --- | --- |
| `Project Documentation.docx`, `.pdf` | The documentation in the faculty's required order: title page, introduction, system architecture, modules, algorithms, architecture diagrams and DFDs, implementation, input and expected output, conclusion, references |
| `AgriCL-Net Project Presentation.pptx` | The review presentation, 25 slides with speaker notes, in the same order |
| `Changes from Previous Version.pdf` | What changed between the version of 21 December and the version of 28 December 2026: results, models, code, documents |
| `Differences from Base Papers.pdf` | What is different from each base paper, and how many results we beat (2), match (1) and do not beat (2) |
| `Base Paper Comparison.pdf` | The long comparison with the three base papers: what each paper is and what it is for, how we beat it or not, and all tables and charts |
| `Application Workflow Guide.pdf` | The app step by step, with every term, model and dataset explained |
| `Slides 8 to 12 Explained.pdf` | The algorithm slides in simple words |
| `Architecture Diagrams/`, `Runtime Pictures/` | The diagrams as pictures; screenshots of the training and the live app |
| `Submission Document.docx` | The project report for submission, with the title page; short and plain |
| `Detailed Document.docx` | The full report with every detail, plus "How the Project Was Built": training settings, how results were measured, problems and fixes, deployment, testing, how to run |
| `AgriCL-Net Explained Simply.docx` | How the project works, the technologies and the changes from the old plan, in very simple words |
| `AgriCL-Net presentation.pptx` | The presentation, 12 slides with speaker notes |
| `Sample Test 1.pdf` | The live app tested with 25 random leaf photos from the internet: each photo, the disease it shows and what the app answered |
| `Sample Test 2 - Healthy Photos.pdf` | Healthy photos on the app before the plant check: all were given a disease name or Unknown |
| `Sample Test 3 - Plant and Health Check.pdf` | The plant and health check: held-back accuracy and 15 real photos before and after |
| `Sample Test 4 - Healthy and Diseased Photos.pdf` | 90 real photos (46 healthy, 44 diseased) before and after, with accuracy and the fix now in the app |
| `Dataset Options for More Plants.pdf` | Datasets that could add more plants, with sizes and training times |
| `Practical Plan - Any Plant.pdf` | How the app can give a useful answer for any plant, in four layers |
| `Further Work.docx` | Limitations found in testing, how to overcome each one, and the recommended order of next steps |
| `Changes.docx` | Every change from the original plan, with the reason |

`files/old files/` holds the base papers, paper notes and the original
documentation and slides.

## Repository layout

| Path | Contents |
| --- | --- |
| `agricl/data/` | Dataset loaders and the combined dataset |
| `agricl/models/` | SAM2-UNet, LinkNet and the classifiers |
| `agricl/training/` | Training programs; `common.py` holds the helpers they share |
| `agricl/cl/` | Continual learning: replay, distillation, weight aligning |
| `agricl/diagnosis/` | What the app uses: masks, severity, plant check, decision, advice, predictors |
| `agricl/evaluation/` | Metrics, tests of the models, results report |
| `app/` | Streamlit app; `app/requirements.txt` is what Streamlit Community Cloud installs |
| `deploy/` | Edge bundle (77 MB with the plant check) and six example photos for the hosted demo (see `deploy/README.md`) |
| `notebooks/` | Kaggle/Colab training notebooks (GPU), generated by `scripts/make_notebooks.py` |
| `scripts/` | Notebook generator, dataset inspection, edge benchmark |
| `tests/` | 182 unit tests (`pytest`) in 18 files; 5 of the files need PyTorch |
| `data/`, `models/` | Datasets and trained models, not committed |

## Run it

Tests (CPU only, no GPU needed):

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pytest -q
```

App with the edge models (no PyTorch; Python 3.11 to 3.14, also a Raspberry Pi
with 64-bit Raspberry Pi OS Bookworm). It finds `deploy/edge_bundle/` by itself:

```bash
python -m pip install -r requirements-edge.txt
streamlit run app/streamlit_app.py
```

App with the full models (more accurate, about 12 s per photo on a CPU):

1. Install Python 3.12 and the Microsoft Visual C++ Redistributable (x64).
2. `py -3.12 -m venv .venv-app` then
   `.venv-app/Scripts/python -m pip install -r requirements-app.txt`
3. Unzip the bundle from notebook 05 into `models/bundle/`.
4. `.venv-app/Scripts/streamlit run app/streamlit_app.py`

The bundle folder defaults to the first of `models/bundle/`,
`models/edge_bundle/` and `deploy/edge_bundle/` that exists. The sidebar lists the
ones that exist; for any other folder, set `AGRICL_BUNDLE` before starting the app. Without any bundle the app runs in a clearly labelled demo mode.
Photos the app cannot identify are saved to `unknown_images/` for the next
learning round, except with the public demo bundle (set
`AGRICL_SAVE_UNKNOWN=1` or `0` to override). Benchmark the edge models with
`python scripts/edge_benchmark.py --bundle deploy/edge_bundle --images <photos>`.

## Training notebooks

The notebooks clone this repository from GitHub, so push changes before
running them. Each first runs with `SMOKE_TEST = True` (40 images, 1 epoch),
then with `False`; training resumes after a disconnect. On Kaggle (2 × T4
GPUs) attach the output of earlier notebooks as input; on Colab, data and
results live in `MyDrive/Colab Notebooks/agricl-net/`. Edit
`scripts/make_notebooks.py`, not the .ipynb files.

| Notebook | What it does |
| --- | --- |
| `01_lesion_segmentation` | Trains SAM2-UNet; Dice and IoU on seen and unseen diseases |
| `02_leaf_and_severity` | SAM2 leaf masks and severity, seen vs. unseen (needs 01) |
| `03_disease_classifier` | Swin-T on lesion crops, calibration, unknown-disease threshold |
| `04_continual_learning` | 5 rounds by crop: fine-tuning vs. replay vs. AgriCL-Net (replay + distillation + weight aligning) |
| `05_app_bundle` | Packs the full models for the app (908 MB) |
| `06_edge_models` | Distils the first students (replaced by 15), exports ONNX, INT8 only where it costs at most 2 points |
| `08_pdsnets_severity` | True severity on 240 PDSNets field photos; separates lesion and leaf error |
| `07_results_report` | CPU: all results into tables and charts (attach the outputs of 02 and 08) |
| `09_plant_health_check` | Trains the plant and health check of the live app |
| `10_lesion_model_v2` | Lesion model with larger photos and healthy photos (needs 01 and 11) |
| `11_combined_dataset` | CPU: merges the datasets into one and removes copies of the same photo (27,649 photos) |
| `12_pdsnets_fair_test` | Test against PDSNets on its own 240 photos (needs 10) |
| `13_tomato_accuracy_test` | Test against PlantKD-CLNet on 10 tomato classes |
| `14_stronger_disease_model` | Swin-B on whole photos, test against PlantHealthNet (needs 03, 10 and 11) |
| `15_small_app_models` | Teaches the small lesion and disease models of the live app (needs 10, 11 and 14) |

Run order on Kaggle: 01, 02, 03, 04, 05, 06, 08, 07, 09, 11, 10, 12, 13,
14, 15.

## Deployment

The live demo runs on Streamlit Community Cloud from this repository: main
file `app/streamlit_app.py`, branch `main`, Python 3.12. It installs
`app/requirements.txt` (NumPy, Pillow, ONNX Runtime, OpenCV headless,
Streamlit) and loads the models in `deploy/edge_bundle/`. Every push to `main`
redeploys it. See `deploy/README.md` for the steps and the licence.

## Datasets and licence

- PlantSeg v7: https://zenodo.org/records/17719108 (Wei et al., Scientific Data
  2026; CC BY-NC 4.0). The main training set; saved to `data/raw/plantseg.zip`.
- PDSNets dataset: https://doi.org/10.34740/kaggle/ds/6620728 (Kaggle). Used
  for the true severity test and the comparison with PDSNets.
- PlantWild v1 (CC BY-NC-ND 4.0), Fruits-360 and FruitNet (CC BY-SA 4.0), Fresh
  and Stale Images and Multiple Plant Diseases (CC0): healthy photos, and more
  diseased leaves from PlantWild.
- A public tomato leaf set (Kaggle, `kaustubhb999/tomatoleaf`): only for the
  comparison with PlantKD-CLNet.

Because PlantSeg is CC BY-NC 4.0, the trained models and the demo are for
research and education, not commercial use.
