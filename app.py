"""Fruit Detector — Streamlit app serving a fine-tuned YOLOv8n model (Apple / Banana / Orange)."""
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

MODEL_PATH = Path(__file__).parent / "best.pt"

st.set_page_config(page_title="Fruit Detector", page_icon="🍎", layout="wide")


@st.cache_resource
def load_model():
    # Cached so the model loads once per server, not on every slider move.
    return YOLO(str(MODEL_PATH))


model = load_model()

st.title("🍎🍌🍊 Fruit Detector")
st.caption(
    "YOLOv8n fine-tuned on the Roboflow *Fruit Detection* dataset. "
    f"Detects: {', '.join(model.names.values())}."
)

with st.sidebar:
    st.header("Settings")
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.40, 0.05,
                     help="Hide detections the model is less sure about than this.")
    st.markdown("---")
    st.markdown("Upload a JPG/PNG with apples, bananas or oranges.")

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])

if uploaded is None:
    st.info("Upload an image to start.")
    st.stop()

image = Image.open(uploaded).convert("RGB")

with st.spinner("Detecting..."):
    result = model.predict(image, conf=conf, imgsz=416, verbose=False)[0]

annotated = result.plot()[:, :, ::-1]  # BGR -> RGB

col_img, col_list = st.columns([3, 2])
with col_img:
    st.subheader("Detections")
    st.image(annotated, use_container_width=True)

with col_list:
    boxes = result.boxes
    st.subheader(f"Detected objects ({len(boxes)})")
    if len(boxes) == 0:
        st.warning("Nothing found above this threshold. Try lowering the slider.")
    else:
        rows = [
            {
                "#": i + 1,
                "Class": model.names[int(c)],
                "Confidence": float(s),
                "Box (x1, y1, x2, y2)": ", ".join(str(int(v)) for v in xyxy),
            }
            for i, (c, s, xyxy) in enumerate(zip(boxes.cls, boxes.conf, boxes.xyxy))
        ]
        df = pd.DataFrame(rows).sort_values("Confidence", ascending=False)
        st.dataframe(
            df,
            hide_index=True,
            use_container_width=True,
            column_config={
                "Confidence": st.column_config.ProgressColumn(
                    "Confidence", format="%.2f", min_value=0.0, max_value=1.0
                )
            },
        )
        st.markdown("**Count per class**")
        st.bar_chart(df["Class"].value_counts(), height=220)
