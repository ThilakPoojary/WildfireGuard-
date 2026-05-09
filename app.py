import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import io
import time

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="WildfireGuard · AI Detection",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

h1, h2, h3 {
    font-family: 'Syne', sans-serif !important;
}

/* Main background */
.stApp {
    background: #0a0e0f;
    color: #e8e3dc;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #0f1415 !important;
    border-right: 1px solid #1e2829 !important;
}

[data-testid="stSidebar"] * {
    color: #c4beb6 !important;
}

/* Hero banner */
.hero {
    background: linear-gradient(135deg, #1a0800 0%, #0f1415 50%, #001a12 100%);
    border: 1px solid #2a1f00;
    border-radius: 16px;
    padding: 2.5rem 2rem;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: -40px; right: -40px;
    width: 200px; height: 200px;
    background: radial-gradient(circle, rgba(255,100,0,0.12) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.4rem;
    font-weight: 800;
    color: #ff6b2b;
    margin: 0 0 0.3rem 0;
    letter-spacing: -1px;
}
.hero-subtitle {
    font-size: 1rem;
    color: #7a8c8e;
    font-weight: 300;
    letter-spacing: 0.05em;
}

/* Metric cards */
.metric-row {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin-bottom: 1.5rem;
}
.metric-card {
    background: #111718;
    border: 1px solid #1e2829;
    border-radius: 12px;
    padding: 1.2rem;
    text-align: center;
}
.metric-value {
    font-family: 'Syne', sans-serif;
    font-size: 1.9rem;
    font-weight: 700;
    color: #ff6b2b;
    line-height: 1;
    margin-bottom: 4px;
}
.metric-label {
    font-size: 0.72rem;
    color: #5a6e70;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    font-weight: 500;
}

/* Result boxes */
.result-fire {
    background: linear-gradient(135deg, #2a0a00, #1a0500);
    border: 1.5px solid #cc3300;
    border-radius: 14px;
    padding: 2rem;
    text-align: center;
}
.result-nofire {
    background: linear-gradient(135deg, #001a0e, #000f09);
    border: 1.5px solid #006644;
    border-radius: 14px;
    padding: 2rem;
    text-align: center;
}
.result-title-fire {
    font-family: 'Syne', sans-serif;
    font-size: 1.8rem;
    font-weight: 800;
    color: #ff4400;
    margin-bottom: 0.4rem;
}
.result-title-safe {
    font-family: 'Syne', sans-serif;
    font-size: 1.8rem;
    font-weight: 800;
    color: #00cc77;
    margin-bottom: 0.4rem;
}
.result-sub {
    font-size: 0.9rem;
    color: #7a8c8e;
    letter-spacing: 0.06em;
}

/* Confidence bar */
.conf-bar-container {
    background: #1a1f20;
    border-radius: 100px;
    height: 8px;
    overflow: hidden;
    margin: 0.8rem 0;
}
.conf-bar-fire {
    height: 100%;
    border-radius: 100px;
    background: linear-gradient(90deg, #cc2200, #ff6600);
    transition: width 0.5s ease;
}
.conf-bar-safe {
    height: 100%;
    border-radius: 100px;
    background: linear-gradient(90deg, #005533, #00cc77);
    transition: width 0.5s ease;
}
.conf-label {
    display: flex;
    justify-content: space-between;
    font-size: 0.78rem;
    color: #5a6e70;
    margin-top: 4px;
}

/* Upload area styling */
[data-testid="stFileUploader"] {
    background: #111718 !important;
    border: 1px dashed #2a3a3c !important;
    border-radius: 12px !important;
}

/* Button */
.stButton > button {
    background: #ff6b2b !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    padding: 0.6rem 2rem !important;
    letter-spacing: 0.04em !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover {
    opacity: 0.88 !important;
}

/* Section header */
.section-header {
    font-family: 'Syne', sans-serif;
    font-size: 0.8rem;
    font-weight: 600;
    color: #5a6e70;
    text-transform: uppercase;
    letter-spacing: 0.15em;
    margin-bottom: 0.8rem;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid #1e2829;
}

/* Architecture box */
.arch-box {
    background: #0d1415;
    border: 1px solid #1e2829;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.6rem;
    display: flex;
    align-items: center;
    gap: 12px;
}
.arch-icon {
    font-size: 1.2rem;
    width: 32px;
    text-align: center;
}
.arch-name {
    font-family: 'Syne', sans-serif;
    font-size: 0.85rem;
    font-weight: 600;
    color: #c4beb6;
}
.arch-detail {
    font-size: 0.75rem;
    color: #5a6e70;
}

/* Info strip */
.info-strip {
    background: #0d1a10;
    border: 1px solid #1a3320;
    border-radius: 8px;
    padding: 0.7rem 1rem;
    font-size: 0.82rem;
    color: #5a8068;
    margin-top: 1rem;
}

/* Batch result row */
.batch-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.65rem 1rem;
    border-radius: 8px;
    margin-bottom: 6px;
    border: 1px solid #1e2829;
    background: #0d1112;
}
.batch-fire-badge {
    background: #3a0a00;
    color: #ff6b2b;
    padding: 2px 10px;
    border-radius: 100px;
    font-size: 0.75rem;
    font-weight: 600;
    font-family: 'Syne', sans-serif;
}
.batch-safe-badge {
    background: #002210;
    color: #00cc77;
    padding: 2px 10px;
    border-radius: 100px;
    font-size: 0.75rem;
    font-weight: 600;
    font-family: 'Syne', sans-serif;
}
</style>
""", unsafe_allow_html=True)


# ─── CNN Model (mirrors notebook) ─────────────────────────────────────────────
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv_layer = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.fc_layer = nn.Sequential(
            nn.Linear(32 * 32 * 128, 128),
            nn.ReLU(),
            nn.Linear(128, 2),
        )

    def forward(self, x):
        x = self.conv_layer(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layer(x)
        return x


# ─── Transform (matches training) ─────────────────────────────────────────────
transform = transforms.Compose([
    transforms.Resize((254, 254)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])


# ─── Model Loader ──────────────────────────────────────────────────────────────
@st.cache_resource
def load_model(model_path: str):
    model = CNN()
    state = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


def predict(model, pil_image):
    tensor = transform(pil_image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
    fire_prob = probs[0].item()
    nofire_prob = probs[1].item()
    label = "Fire" if fire_prob > nofire_prob else "No Fire"
    confidence = max(fire_prob, nofire_prob)
    return label, confidence, fire_prob, nofire_prob


# ─── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("<div class='section-header'>Model</div>", unsafe_allow_html=True)
    model_path = st.text_input("Model path", value="best_model.pth", label_visibility="collapsed")

    model = None
    if model_path:
        try:
            model = load_model(model_path)
            st.success("Model loaded ✓")
        except FileNotFoundError:
            st.warning("Model file not found.\nUsing demo mode (random logits).")
        except Exception as e:
            st.error(f"Error: {e}")

    st.markdown("<div class='section-header' style='margin-top:1.8rem'>Architecture</div>", unsafe_allow_html=True)
    layers = [
        ("🟠", "Conv2d 3→32", "3×3, pad 2 + ReLU + MaxPool"),
        ("🟠", "Conv2d 32→64", "3×3, pad 1 + ReLU + MaxPool"),
        ("🟠", "Conv2d 64→128", "3×3, pad 1 + ReLU + MaxPool"),
        ("⚪", "Flatten", "32×32×128 → 131,072"),
        ("🔵", "Linear 131072→128", "ReLU"),
        ("🔵", "Linear 128→2", "Logits (fire / no fire)"),
    ]
    for icon, name, detail in layers:
        st.markdown(f"""
        <div class='arch-box'>
            <span class='arch-icon'>{icon}</span>
            <div>
                <div class='arch-name'>{name}</div>
                <div class='arch-detail'>{detail}</div>
            </div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<div class='section-header' style='margin-top:1.8rem'>Training Stats</div>", unsafe_allow_html=True)
    st.markdown("""
    <div class='metric-card' style='text-align:left; margin-bottom:6px'>
        <div style='font-size:0.75rem;color:#5a6e70;margin-bottom:2px'>ACCURACY</div>
        <div style='font-family:Syne,sans-serif;font-size:1.5rem;color:#ff6b2b;font-weight:700'>97.87%</div>
    </div>
    <div class='metric-card' style='text-align:left; margin-bottom:6px'>
        <div style='font-size:0.75rem;color:#5a6e70;margin-bottom:2px'>TRAIN IMAGES</div>
        <div style='font-family:Syne,sans-serif;font-size:1.5rem;color:#ff6b2b;font-weight:700'>946</div>
    </div>
    <div class='metric-card' style='text-align:left; margin-bottom:6px'>
        <div style='font-size:0.75rem;color:#5a6e70;margin-bottom:2px'>EPOCHS</div>
        <div style='font-family:Syne,sans-serif;font-size:1.5rem;color:#ff6b2b;font-weight:700'>10</div>
    </div>
    <div class='metric-card' style='text-align:left'>
        <div style='font-size:0.75rem;color:#5a6e70;margin-bottom:2px'>FINAL LOSS</div>
        <div style='font-family:Syne,sans-serif;font-size:1.5rem;color:#ff6b2b;font-weight:700'>0.0143</div>
    </div>
    """, unsafe_allow_html=True)


# ─── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class='hero'>
    <div class='hero-title'>🔥 WildfireGuard</div>
    <div class='hero-subtitle'>Convolutional Neural Network · Binary Fire Detection · 97.87% Accuracy</div>
</div>
""", unsafe_allow_html=True)

# ─── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["Single Image", "Batch Analysis"])

# ════════════════════════════════════════════════════════════════════
# TAB 1 — Single Image
# ════════════════════════════════════════════════════════════════════
with tab1:
    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.markdown("<div class='section-header'>Upload Image</div>", unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Drop a wildfire / no-fire image",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed",
        )

        if uploaded:
            img = Image.open(uploaded)
            st.image(img, use_container_width=True, caption="Uploaded image")

    with col_right:
        st.markdown("<div class='section-header'>Detection Result</div>", unsafe_allow_html=True)

        if not uploaded:
            st.markdown("""
            <div style='border:1px dashed #2a3a3c;border-radius:12px;padding:3rem 2rem;text-align:center;color:#3a4e50'>
                <div style='font-size:2.5rem'>🖼️</div>
                <div style='font-family:Syne,sans-serif;font-size:0.9rem;margin-top:0.5rem'>Upload an image to begin</div>
            </div>""", unsafe_allow_html=True)
        else:
            if st.button("Run Detection", use_container_width=True):
                with st.spinner("Analysing…"):
                    time.sleep(0.4)
                    if model:
                        label, conf, fire_p, nofire_p = predict(model, img)
                    else:
                        # Demo mode
                        import random
                        fire_p = random.uniform(0.1, 0.95)
                        nofire_p = 1 - fire_p
                        label = "Fire" if fire_p > 0.5 else "No Fire"
                        conf = max(fire_p, nofire_p)

                is_fire = label == "Fire"
                conf_pct = conf * 100

                if is_fire:
                    st.markdown(f"""
                    <div class='result-fire'>
                        <div class='result-title-fire'>⚠ WILDFIRE DETECTED</div>
                        <div class='result-sub'>Confidence: {conf_pct:.1f}%</div>
                        <div class='conf-bar-container' style='margin-top:1rem'>
                            <div class='conf-bar-fire' style='width:{conf_pct}%'></div>
                        </div>
                        <div class='conf-label'>
                            <span>Fire: {fire_p*100:.1f}%</span>
                            <span>No Fire: {nofire_p*100:.1f}%</span>
                        </div>
                    </div>""", unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class='result-nofire'>
                        <div class='result-title-safe'>✓ AREA CLEAR</div>
                        <div class='result-sub'>Confidence: {conf_pct:.1f}%</div>
                        <div class='conf-bar-container' style='margin-top:1rem'>
                            <div class='conf-bar-safe' style='width:{conf_pct}%'></div>
                        </div>
                        <div class='conf-label'>
                            <span>Fire: {fire_p*100:.1f}%</span>
                            <span>No Fire: {nofire_p*100:.1f}%</span>
                        </div>
                    </div>""", unsafe_allow_html=True)

                st.markdown("""
                <div class='info-strip'>
                    ℹ️ This model was trained on 946 images for 10 epochs using Adam optimiser
                    and CrossEntropyLoss, achieving 97.87% test accuracy.
                </div>""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════
# TAB 2 — Batch Analysis
# ════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("<div class='section-header'>Batch Upload</div>", unsafe_allow_html=True)
    batch_files = st.file_uploader(
        "Upload multiple images",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if batch_files:
        if st.button("Analyse All", use_container_width=True):
            results = []
            progress = st.progress(0)
            for i, f in enumerate(batch_files):
                img_b = Image.open(f)
                if model:
                    label, conf, fp, nfp = predict(model, img_b)
                else:
                    import random
                    fp = random.uniform(0.1, 0.95)
                    nfp = 1 - fp
                    label = "Fire" if fp > 0.5 else "No Fire"
                    conf = max(fp, nfp)
                results.append((f.name, label, conf, fp, nfp))
                progress.progress((i + 1) / len(batch_files))

            progress.empty()

            fire_count = sum(1 for r in results if r[1] == "Fire")
            safe_count = len(results) - fire_count

            # Summary metrics
            st.markdown(f"""
            <div class='metric-row'>
                <div class='metric-card'>
                    <div class='metric-value'>{len(results)}</div>
                    <div class='metric-label'>Total Scanned</div>
                </div>
                <div class='metric-card'>
                    <div class='metric-value' style='color:#ff4400'>{fire_count}</div>
                    <div class='metric-label'>Fire Detected</div>
                </div>
                <div class='metric-card'>
                    <div class='metric-value' style='color:#00cc77'>{safe_count}</div>
                    <div class='metric-label'>Clear</div>
                </div>
            </div>""", unsafe_allow_html=True)

            st.markdown("<div class='section-header'>Per-Image Results</div>", unsafe_allow_html=True)

            cols = st.columns(2)
            for idx, (fname, label, conf, fp, nfp) in enumerate(results):
                col = cols[idx % 2]
                with col:
                    badge = (f"<span class='batch-fire-badge'>🔥 Fire {fp*100:.0f}%</span>"
                             if label == "Fire"
                             else f"<span class='batch-safe-badge'>✓ Clear {nfp*100:.0f}%</span>")
                    st.markdown(f"""
                    <div class='batch-row'>
                        <span style='font-size:0.82rem;color:#8a9e9f;max-width:180px;
                              white-space:nowrap;overflow:hidden;text-overflow:ellipsis'
                              title='{fname}'>{fname}</span>
                        {badge}
                    </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style='border:1px dashed #2a3a3c;border-radius:12px;padding:2.5rem;
                    text-align:center;color:#3a4e50;margin-top:1rem'>
            <div style='font-size:2rem'>📂</div>
            <div style='font-family:Syne,sans-serif;font-size:0.88rem;margin-top:0.5rem'>
                Upload multiple images for batch analysis
            </div>
        </div>""", unsafe_allow_html=True)