import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# -----------------------
# Config
# -----------------------
IMG_SIZE = 256
CLASS_NAMES = ['cat', 'dog']  # must match training folders

# -----------------------
# Load model (cached)
# -----------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("cat_dog_cnn.keras")

model = load_model()

# -----------------------
# UI
# -----------------------
st.set_page_config(page_title="Cat vs Dog Classifier", layout="centered")

st.title("🐱🐶 Cat vs Dog Classifier")
st.write("Upload an image and the model will predict whether it is a **cat** or a **dog**.")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

# -----------------------
# Prediction logic
# -----------------------
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Preprocess
    img = image.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    prediction = model.predict(img_array)
    class_index = np.argmax(prediction)
    confidence = np.max(prediction)

    st.markdown("---")
    st.subheader("Prediction")
    st.write(f"**Class:** {CLASS_NAMES[class_index]}")
    st.write(f"**Confidence:** {confidence:.2f}")
