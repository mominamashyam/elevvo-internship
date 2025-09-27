
import streamlit as st
import numpy as np
from PIL import Image
import io, json, os

st.title("🚦 Traffic Sign Recognition")
st.write("Upload an image. If `models/traffic_sign_model.h5` and `models/labels.json` exist, we'll run inference.")

img_file = st.file_uploader("Upload an image", type=["jpg","jpeg","png"])

model = None
labels = None
try:
    import tensorflow as tf
    if os.path.exists("models/traffic_sign_model.h5"):
        model = tf.keras.models.load_model("models/traffic_sign_model.h5")
    if os.path.exists("models/labels.json"):
        with open("models/labels.json","r") as f:
            labels = json.load(f)
    if model:
        st.success("Loaded CNN model.")
except Exception as e:
    st.info("TensorFlow not available in this environment; the UI still works.")

def preprocess(img: Image.Image, size=(32,32)):
    img = img.convert("RGB").resize(size)
    x = np.array(img)/255.0
    x = np.expand_dims(x, axis=0)
    return x

if img_file is not None:
    image = Image.open(img_file)
    st.image(image, caption="Uploaded", use_container_width=True)
    if model is None:
        st.warning("Model not found. Place your trained model at `models/traffic_sign_model.h5` and labels at `models/labels.json`.")
    else:
        x = preprocess(image, size=(32,32))
        pred = model.predict(x, verbose=0)[0]
        cls = int(np.argmax(pred))
        conf = float(np.max(pred))
        name = labels.get(str(cls), f"class {cls}") if isinstance(labels, dict) else f"class {cls}"
        st.success(f"Prediction: **{name}**  |  Confidence: **{conf:.2%}**")
