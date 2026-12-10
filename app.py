"""Fruit Detector — Streamlit app serving a fine-tuned YOLOv8n model (Apple / Banana / Orange)."""
import io
import time
from pathlib import Path

import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "best.pt"
SAMPLES_DIR = ROOT / "samples"

# One colour per class, used for boxes, chips and confidence bars so they all match.
CLASS_STYLE = {
    "Apple": {"color": "#D7263D", "text": "#FFFFFF", "emoji": "🍎"},
    "Banana": {"color": "#E9B10A", "text": "#1F2A22", "emoji": "🍌"},
    "Orange": {"color": "#F27A1A", "text": "#FFFFFF", "emoji": "🍊"},
}
FALLBACK = {"color": "#2F5D3A", "text": "#FFFFFF", "emoji": "🔹"}

st.set_page_config(page_title="Fruit Detector", page_icon="🍎", layout="wide")

# ---------------------------------------------------------------- styling
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,800&family=DM+Sans:wght@400;500;700&display=swap');

html, body, [class*="css"], .stMarkdown, p, label, span, div { font-family: 'DM Sans', sans-serif; }
h1, h2, h3, .hero-title { font-family: 'Bricolage Grotesque', sans-serif !important; letter-spacing: -0.02em; }
.block-container { padding-top: 3.2rem; max-width: 1200px; }
#MainMenu, footer { visibility: hidden; }

/* Hero */
.hero { padding: 1.6rem 1.8rem; border-radius: 22px; margin-bottom: 1.4rem;
        background: radial-gradient(circle at 92% 20%, #FFE3C2 0, transparent 38%),
                    radial-gradient(circle at 75% 110%, #FFD6DA 0, transparent 40%),
                    #F2EBDD;
        border: 1px solid #E7DCC7; }
.eyebrow { font-size: .78rem; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; color: #2F5D3A; }
.hero-title { font-size: 2.9rem; font-weight: 800; line-height: 1.05; margin: .35rem 0 .5rem; color: #1F2A22; }
.hero-sub { color: #4B5A4F; font-size: 1.02rem; max-width: 640px; margin-bottom: .9rem; }
.chip { display: inline-block; padding: .28rem .75rem; border-radius: 999px; font-size: .85rem;
        font-weight: 700; margin-right: .4rem; }

/* Stat cards */
.stat { background: #FFFFFF; border: 1px solid #ECE3D2; border-radius: 16px; padding: .9rem 1.1rem; }
.stat-label { font-size: .74rem; text-transform: uppercase; letter-spacing: .1em; color: #7A857C; font-weight: 700; }
.stat-value { font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.9rem; font-weight: 800; color: #1F2A22; line-height: 1.2; }

/* Detection list */
.det { display: flex; align-items: center; gap: .8rem; background: #FFFFFF; border: 1px solid #ECE3D2;
       border-left-width: 6px; border-radius: 14px; padding: .7rem .9rem; margin-bottom: .55rem; }
.det-emoji { font-size: 1.6rem; }
.det-body { flex: 1; }
.det-top { display: flex; justify-content: space-between; font-weight: 700; color: #1F2A22; }
.det-conf { font-variant-numeric: tabular-nums; }
.bar { height: 7px; background: #F0E9DC; border-radius: 99px; margin: .35rem 0 .25rem; overflow: hidden; }
.bar > span { display: block; height: 100%; border-radius: 99px; }
.det-box { font-size: .75rem; color: #8A948C; font-variant-numeric: tabular-nums; }

/* Empty state */
.empty { text-align: center; padding: 2.4rem 1rem; border: 2px dashed #DCCFB6; border-radius: 20px;
         color: #5E6B61; background: #FFFDF8; }
.empty b { color: #1F2A22; }

/* Image frame */
[data-testid="stImage"] img { border-radius: 16px; max-height: 560px; object-fit: contain; }
.section-title { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 1.25rem; margin: .2rem 0 .7rem; }

/* Sidebar */
[data-testid="stSidebar"] { border-right: 1px solid #E7DCC7; }
.model-card { background: #FFFFFF; border: 1px solid #ECE3D2; border-radius: 14px; padding: .8rem 1rem; font-size: .9rem; }
.model-card div { display: flex; justify-content: space-between; padding: .18rem 0; }
.model-card span:last-child { font-weight: 700; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- model + helpers
@st.cache_resource
def load_model():
    # Cached so the model loads once per server, not on every slider move.
    m = YOLO(str(MODEL_PATH))
    m.predict(Image.new("RGB", (416, 416)), imgsz=416, verbose=False)  # warm-up so the first real run is fast
    return m


def style_for(name):
    return CLASS_STYLE.get(name, FALLBACK)


def draw_boxes(image, detections, show_labels=True):
    """Draw class-coloured boxes with rounded label tags (matches the UI colours)."""
    img = image.copy()
    draw = ImageDraw.Draw(img)
    w, h = img.size
    line = max(3, round(min(w, h) / 160))
    font = ImageFont.load_default(size=max(14, round(min(w, h) / 18)))
    for d in detections:
        s = style_for(d["name"])
        x1, y1, x2, y2 = d["box"]
        draw.rectangle([x1, y1, x2, y2], outline=s["color"], width=line)
        if show_labels:
            label = f"{d['name']}  {d['conf']:.0%}"
            tb = draw.textbbox((0, 0), label, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            pad = max(4, th // 3)
            ty = y1 - th - 2 * pad if y1 - th - 2 * pad > 0 else y1  # inside the box if no room above
            draw.rounded_rectangle([x1, ty, x1 + tw + 2 * pad, ty + th + 2 * pad], radius=pad, fill=s["color"])
            draw.text((x1 + pad, ty + pad - tb[1]), label, fill=s["text"], font=font)
    return img


def stat(label, value):
    return f'<div class="stat"><div class="stat-label">{label}</div><div class="stat-value">{value}</div></div>'


model = load_model()
class_names = list(model.names.values())

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.40, 0.05,
                     help="Hide detections the model is less sure about than this.")
    show_labels = st.toggle("Show labels on image", value=True)
    st.markdown("### 🧠 Model")
    st.markdown(
        """<div class="model-card">
        <div><span>Architecture</span><span>YOLOv8n</span></div>
        <div><span>Epochs</span><span>25</span></div>
        <div><span>mAP50 (val)</span><span>1.00</span></div>
        <div><span>mAP50-95 (val)</span><span>0.94</span></div>
        </div>""",
        unsafe_allow_html=True,
    )
    st.caption("Trained on the Roboflow *Fruit Detection* dataset (CC BY 4.0). "
               "Works best on clear, close-up photos.")

# ---------------------------------------------------------------- hero
chips = "".join(
    f'<span class="chip" style="background:{style_for(n)["color"]};color:{style_for(n)["text"]}">'
    f'{style_for(n)["emoji"]} {n}</span>'
    for n in class_names
)
st.markdown(
    f"""<div class="hero">
      <div class="eyebrow">YOLOv8 · Object detection</div>
      <div class="hero-title">Fruit Detector</div>
      <div class="hero-sub">Upload a photo and the model finds every apple, banana and orange in it,
      with a box, a label and a confidence score for each one.</div>
      {chips}
    </div>""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- input
source = st.segmented_control("Image source", ["📤 Upload", "🧺 Try a sample"],
                              default="📤 Upload", label_visibility="collapsed")

image, image_name = None, None
if source == "🧺 Try a sample":
    samples = sorted(SAMPLES_DIR.glob("*.jpg"), key=lambda p: (p.stem != "mixed_fruit", p.stem))
    pick = st.selectbox("Sample image", samples, format_func=lambda p: p.stem.replace("_", " ").title())
    if pick:
        image, image_name = Image.open(pick).convert("RGB"), pick.name
else:
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"],
                                label_visibility="collapsed")
    if uploaded:
        image, image_name = Image.open(uploaded).convert("RGB"), uploaded.name

if image is None:
    st.markdown(
        '<div class="empty"><div style="font-size:2.4rem">🍎 🍌 🍊</div>'
        "<b>Drop a JPG or PNG above to start.</b><br>No fruit photo handy? Switch to <b>Try a sample</b>.</div>",
        unsafe_allow_html=True,
    )
    st.stop()

# ---------------------------------------------------------------- inference
with st.spinner("Looking for fruit..."):
    t0 = time.perf_counter()
    result = model.predict(image, conf=conf, imgsz=416, verbose=False)[0]
    ms = (time.perf_counter() - t0) * 1000

detections = sorted(
    (
        {"name": model.names[int(c)], "conf": float(s), "box": [int(v) for v in xyxy]}
        for c, s, xyxy in zip(result.boxes.cls, result.boxes.conf, result.boxes.xyxy)
    ),
    key=lambda d: d["conf"],
    reverse=True,
)
annotated = draw_boxes(image, detections, show_labels)

# ---------------------------------------------------------------- stats row
avg = sum(d["conf"] for d in detections) / len(detections) if detections else 0
found = sorted({d["name"] for d in detections})
c1, c2, c3, c4 = st.columns(4)
c1.markdown(stat("Objects", len(detections)), unsafe_allow_html=True)
c2.markdown(stat("Classes found", len(found)), unsafe_allow_html=True)
c3.markdown(stat("Avg confidence", f"{avg:.0%}" if detections else "–"), unsafe_allow_html=True)
c4.markdown(stat("Inference", f"{ms:.0f} ms"), unsafe_allow_html=True)
st.write("")

# ---------------------------------------------------------------- results
col_img, col_list = st.columns([3, 2], gap="large")

with col_img:
    tab_det, tab_orig = st.tabs(["🎯 Detections", "🖼️ Original"])
    with tab_det:
        st.image(annotated, width="stretch")
    with tab_orig:
        st.image(image, width="stretch")
    buf = io.BytesIO()
    annotated.save(buf, format="PNG")
    st.download_button("⬇️ Download annotated image", buf.getvalue(),
                       file_name=f"detected_{Path(image_name).stem}.png", mime="image/png")

with col_list:
    st.markdown(f'<div class="section-title">Detected objects ({len(detections)})</div>',
                unsafe_allow_html=True)
    if not detections:
        st.warning("Nothing found above this threshold. Try lowering the slider.")
    else:
        cards = []
        for i, d in enumerate(detections, 1):
            s = style_for(d["name"])
            x1, y1, x2, y2 = d["box"]
            cards.append(
                f'<div class="det" style="border-left-color:{s["color"]}">'
                f'<div class="det-emoji">{s["emoji"]}</div><div class="det-body">'
                f'<div class="det-top"><span>#{i} {d["name"]}</span>'
                f'<span class="det-conf">{d["conf"]:.1%}</span></div>'
                f'<div class="bar"><span style="width:{d["conf"]*100:.1f}%;background:{s["color"]}"></span></div>'
                f'<div class="det-box">box ({x1}, {y1}) → ({x2}, {y2})</div>'
                f"</div></div>"
            )
        st.markdown("".join(cards), unsafe_allow_html=True)

        counts = {n: sum(d["name"] == n for d in detections) for n in found}
        summary = " ".join(
            f'<span class="chip" style="background:{style_for(n)["color"]};color:{style_for(n)["text"]}">'
            f'{style_for(n)["emoji"]} {n} × {k}</span>'
            for n, k in counts.items()
        )
        st.markdown(f'<div style="margin-top:.6rem">{summary}</div>', unsafe_allow_html=True)
