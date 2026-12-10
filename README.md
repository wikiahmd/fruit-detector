# 🍎🍌🍊 Fruit Detector — YOLOv8 + Streamlit

Upload a photo and the app draws bounding boxes around **apples, bananas and oranges**, with a confidence slider and a table of detections.

- **Live app:** https://YOUR-APP.streamlit.app  <!-- replace after deploying -->
- **Model:** YOLOv8n (COCO-pretrained) fine-tuned for 25 epochs with `ultralytics`
- **Dataset:** [Fruit Detection v1](https://universe.roboflow.com/fruit-onxba/fruit-detection-skagr/dataset/1) — Roboflow Universe, CC BY 4.0 (627 train / 60 valid / 30 test, 3 classes)

## Results (validation set, best weights)

| Metric | Value |
|---|---|
| mAP50 (val) | **1.000** |
| mAP50-95 (val) | 0.939 |
| mAP50 (test) | 1.000 |
| mAP50-95 (test) | 0.948 |
| Epochs | 25 (imgsz 416, CPU) |

Full per-epoch log and curves: [`train_fruit_yolov8.ipynb`](train_fruit_yolov8.ipynb).

## Repo layout

| File | Purpose |
|---|---|
| `app.py` | Streamlit app (upload → detect → boxes + detection table) |
| `best.pt` | Trained weights (~6 MB) |
| `train_fruit_yolov8.ipynb` | Training notebook, all epochs + final mAP50 |
| `requirements.txt`, `packages.txt` | Python and system dependencies for Streamlit Cloud |

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Retrain

Download the dataset from Roboflow in **YOLOv8** format, unzip it to `data/`, then run the notebook top to bottom.

## Limitation

Most training images show a single fruit with a box covering the whole frame, so the model is strongest on close-up, single-fruit photos and weaker at separating several fruits in one cluttered scene.
