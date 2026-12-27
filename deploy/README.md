# Hosted demo files

Used by the Streamlit app when no other model bundle is present
(for example on Streamlit Community Cloud).

| Path | Contents |
| --- | --- |
| `edge_bundle/` | Edge models from notebook 15: MobileNetV3 classifier (FP32 ONNX, 17 MB) and LinkNet-ResNet18 lesion model (FP32 ONNX, 44 MB), about 61 MB; plant and health check from notebook 09: MobileNetV3 (FP32 ONNX, `plant_check.onnx` and `plant_check.json`), about 16 MB |
| `examples/` | Six PlantSeg test photos, resized to 640 px; apple rust and wheat stripe rust are diseases held out of all training |

The public demo does not store uploaded photos (set `AGRICL_SAVE_UNKNOWN=1` to
change this on a private install).

## Licence and attribution

The disease and lesion models were trained on PlantSeg and the example photos come from it:
Wei, T. et al. "A Large-Scale In-the-Wild Dataset for Plant Disease
Segmentation" (PlantSeg). Scientific Data, 13, 205, 2026.
Dataset: https://zenodo.org/records/17719108, licensed CC BY-NC 4.0.
The models and photos may be used for research and education, not
commercially.

The disease model, the lesion model and the plant and health check were also trained on PlantWild v1 (CC BY-NC-ND 4.0),
Fruits-360 (CC BY-SA 4.0), FruitNet (CC BY-SA 4.0), Fresh and Stale Images (CC0)
and Multiple Plant Diseases (CC0), the healthy photos only for the lesion model and the plant check; see
notebook 09 for the sources. The photos
are not included here.

## Deploy on Streamlit Community Cloud

1. Sign in at https://share.streamlit.io with GitHub.
2. Create app: repository `Dev02005/AGRICL-NET`, branch `main`,
   main file `app/streamlit_app.py`.
3. Advanced settings: Python 3.12 (onnxruntime has no wheel for newer versions yet).
4. Deploy. `app/requirements.txt` is installed automatically.
