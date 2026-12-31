"""One Streamlit app that serves every group member's best model."""
import json
from pathlib import Path
import cv2, joblib, numpy as np, streamlit as st
from PIL import Image, ImageOps
from features import extract, letterbox

ROOT = Path(__file__).parent
PROJECTS = json.loads((ROOT / "projects.json").read_text(encoding="utf-8"))

@st.cache_resource
def load(path):
    if path.endswith(".keras"):
        from tensorflow import keras
        return keras.models.load_model(ROOT / path, compile=False)
    return joblib.load(ROOT / path)

def predict(cfg, im):
    """Returns (class name, probabilities or None)."""
    a, model = letterbox(im), load(cfg["file"])
    if cfg["input"] == "cnn128":
        prob = model.predict(a[None].astype("float32") / 255, verbose=0)[0]
        return cfg["classes"][int(prob.argmax())], prob
    if cfg["input"] == "features": x = extract(a)[0][None]
    else: x = cv2.resize(a, (32, 32), interpolation=cv2.INTER_AREA).reshape(1, -1).astype(np.float32) / 255
    prob = model.predict_proba(x)[0] if hasattr(model, "predict_proba") else None
    return cfg["classes"][int(model.predict(x)[0])], prob

if __name__ == "__main__":
    st.set_page_config(page_title="Somali Clothing Image Classifier")
    st.title("Somali Clothing Image Classifier")
    cfg = PROJECTS[st.selectbox("Project", list(PROJECTS))]
    up = st.file_uploader("Upload one image", type=["jpg", "jpeg", "png", "webp"])
    if up:
        im = ImageOps.exif_transpose(Image.open(up)).convert("RGB")
        st.image(im, width=320)
        name, prob = predict(cfg, im)
        st.subheader(f"Prediction: {name}")
        if prob is not None: st.bar_chart({c: float(p) for c, p in zip(cfg["classes"], prob)})
