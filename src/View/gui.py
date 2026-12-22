import numpy as np
import sys
import streamlit as st
from pathlib import Path
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.Controller.controller import get_prediction

CKPT_DIR = ROOT / "src/Model/checkpoints"

st.set_page_config(page_title="Simple Number Recognition")
st.title("Simple Number Recognition")

ckpt_files = sorted(CKPT_DIR.glob("*.pt"))
if not ckpt_files:
    st.error(f"No checkpoints found in {CKPT_DIR}")
    st.stop()

selected = st.selectbox("Model (checkpoint)", [p.name for p in ckpt_files])
ckpt_path = CKPT_DIR / selected

uploaded = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])

if uploaded is not None:
    tmp = ROOT / "temp_upload.png"
    Image.open(uploaded).save(tmp)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Input image")
        st.image(uploaded, use_container_width=True)

    try:
        result = get_prediction(str(tmp), str(ckpt_path))
        prediction, confidence = result[0], result[1]
        input_tensor = result[2] if len(result) > 2 else None

        with col2:
            st.subheader("Prediction")
            st.metric("Digit", str(prediction))
            st.metric("Confidence", f"{confidence:.2f}%")

            if input_tensor is not None:
                arr = input_tensor.detach().cpu().squeeze().numpy()
                img28 = Image.fromarray((arr * 255).astype(np.uint8)) \
                             .resize((280, 280), Image.NEAREST)
                st.image(img28, caption="Preprocessed 28×28 (nearest-neighbour)")
    except Exception as e:
        st.error(f"Prediction failed: {e}")