# Hosted demo files

Used by the Streamlit app when no other model bundle is present
(for example on Streamlit Community Cloud).

| Path | Contents |
| --- | --- |
| `edge_bundle/` | Edge models from notebook 06b: MobileNetV3 classifier (FP32 ONNX) and LinkNet-ResNet18 lesion model (INT8 ONNX), about 28 MB |
| `examples/` | Six PlantSeg test photos, resized to 640 px; apple rust and wheat stripe rust are diseases held out of all training |

The public demo does not store uploaded photos (set `AGRICL_SAVE_UNKNOWN=1` to
change this on a private install).

## Licence and attribution

The models were trained on PlantSeg and the example photos come from it:
Wei, T. et al. "A Large-Scale In-the-Wild Dataset for Plant Disease
Segmentation" (PlantSeg). Scientific Data, 13, 205, 2026.
Dataset: https://zenodo.org/records/17719108, licensed CC BY-NC 4.0.
The models and photos may be used for research and education, not
commercially.

## Deploy on Streamlit Community Cloud

1. Sign in at https://share.streamlit.io with GitHub.
2. Create app: repository `Dev02005/AGRICL-NET`, branch `main`,
   main file `app/streamlit_app.py`.
3. Advanced settings: Python 3.12 (onnxruntime has no wheel for newer versions yet).
4. Deploy. `app/requirements.txt` is installed automatically.
