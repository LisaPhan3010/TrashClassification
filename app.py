import sys
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

sys.path.insert(0, 'src')
from predict import CLASSNAMES, CATEGORY_MAP
from data import IMG_HEIGHT, IMG_WIDTH

st.set_page_config(page_title="Waste Classifier", layout="centered")

st.title("Waste Classifier")
st.write("Upload an image of an item and the model will predict which bin it belongs in.")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model('model/best_model.h5')

model = load_model()

upload_file = st.file_uploader("Choose an image ...", type=["jpg", "jpeg", "png"])

if upload_file:
    img = Image.open(upload_file).convert("RGB")
    st.image(img, width=300)

    img_sesize = img.resize((IMG_WIDTH, IMG_HEIGHT))
    arr = np.array(img_sesize)/255.0
    arr = np.expand_dims(arr, 0)
    probs = model.predict(arr, verbose=0)[0]
    index = np.argmax(probs)
    fine_label = CLASSNAMES[index]
    main_category = CATEGORY_MAP[fine_label]
    confidence = float(probs[index])

    st.markdown(f"**Prediction:** {fine_label} ({main_category})")

    BIN_EMOJI = {"recycle": "♻️", "trash": "🗑️", "compost": "🌱"}

    st.metric(label="Item", value=fine_label)
    st.metric(label="Bin", value=f"{BIN_EMOJI[main_category]} {main_category}")
    st.metric(label="Confidence", value=f"{confidence:.0%}")

