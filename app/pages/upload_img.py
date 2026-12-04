import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt
from pathlib import Path
import os
import numpy as np
from PIL import Image
from PIL import ImageOps
import sys
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
  sys.path.insert(0, str(ROOT_DIR))
from model import Model, categorical_focal_loss

st.set_page_config(
    page_title="Image Evaluation",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.title("Image Evaluation")
st.write("Upload the image you want to evaluate")


IMAGE_DIR = Path('/Users/kcavalli/Library/CloudStorage/OneDrive-SouthOrangetownCentralSchoolDistrict/datasets')
H, W = 224, 224
BATCH_SIZE = 32
MODEL_WEIGHT_PATH = 'lung_cancer.keras'

@st.cache_resource
def load_trained_model():
    model = Model(IMAGE_DIR, H, W, BATCH_SIZE)
    model.comp()
    
    if os.path.exists(MODEL_WEIGHT_PATH):
        custom_loss = categorical_focal_loss(gamma=2.5, alpha=1.0)
        model.keras_model = tf.keras.models.load_model(
            MODEL_WEIGHT_PATH,
            custom_objects={'focal_loss_fixed': custom_loss},
            safe_mode=False
        )
    else:
        raise FileNotFoundError(f"Missing weights file at {MODEL_WEIGHT_PATH}. Run train.py first!")
    
    return model
try:
    with st.spinner("Loading pre-trained model weights..."):
        model = load_trained_model()
except Exception as e:
    st.error(str(e))
    st.stop()

test_path = Path(model.data_dir) / 'test'
test_dataset = tf.keras.utils.image_dataset_from_directory(
    str(test_path),
    image_size=(H, W),
    batch_size=BATCH_SIZE,
    label_mode='categorical',
    shuffle=True,
)
categories = sorted(test_dataset.class_names)
model.class_names = categories


file_path= st.file_uploader("Choose an image: ", type=["png", "jpg", "jpeg", "gif", "bmp"])
if file_path:
  img = Image.open(file_path).convert("RGB")
  st.write(f"Loaded: {file_path} ({img.size})")
  resized_img=ImageOps.fit(img, (224,224))

  prediction = model.predict(tf.convert_to_tensor(resized_img))
  predicted_class = np.argmax(prediction, axis=-1)[0]
  st.write(f"Predicted Class: {categories[predicted_class]}")
  model.grad_cam(resized_img)

  fig = model.grad_cam(resized_img)
  if fig is None:
    fig = plt.gcf()
  st.pyplot(fig)
else:
  st.write("No image selected.")

