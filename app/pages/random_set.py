import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt
from pathlib import Path
import os
import numpy as np
import sys
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
  sys.path.insert(0, str(ROOT_DIR))
from model import Model, categorical_focal_loss

st.set_page_config(
    page_title="Random Test Dataset",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.title("Random Test Dataset")
st.write("Predict a random set of 10 images")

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

st.sidebar.header("Controls")
st.sidebar.write("**Verified Class Order:**", categories)

if "single_acc" not in st.session_state:
    st.session_state.single_acc = []
if "cum_acc" not in st.session_state:
    st.session_state.cum_acc = []

new_batch = False
if st.sidebar.button("Sample New Test Batch (10 Images)", type="primary", key="sample_batch_btn") or "images" not in st.session_state:
    for img_batch, lbl_batch in test_dataset.take(1):
        st.session_state.images = img_batch[:10]
        st.session_state.true_labels = lbl_batch[:10]
        new_batch = True
        break

# Stop cleanly if test_dataset had 0 batches
if "images" not in st.session_state:
    st.error(f"No images were loaded from {test_path}. Check that the folder contains class subfolders with images.")
    st.stop()

images = st.session_state.images
true_labels = st.session_state.true_labels

predictions = model.predict(tf.convert_to_tensor(images))
predicted_classes = np.argmax(predictions, axis=-1)
actual_classes = np.argmax(true_labels.numpy(), axis=-1)

st.subheader("AI Model Prediction Results")
cols = st.columns(5)  
successes= 0

for i in range(len(predicted_classes)):
    p_idx = predicted_classes[i]
    t_idx = actual_classes[i]
    pred_name = categories[p_idx]
    actual_name = categories[t_idx]
    
    with cols[i % 5]:
        st.markdown(f"**Image {i+1}**")
        if pred_name == actual_name:
            st.success(f"Pred: {pred_name}\n\nActual: {actual_name}")
            successes += 1
        else:
            st.error(f"Pred: {pred_name}\n\nActual: {actual_name}")

if new_batch:
    st.session_state.single_acc.append(successes)
    prev_cum = st.session_state.cum_acc[-1] if st.session_state.cum_acc else 0
    st.session_state.cum_acc.append(prev_cum + successes)

st.divider()

st.subheader("Grad-CAM Heatmap Visualizations")
with st.spinner("Generating Grad-CAM heatmaps..."):
    plt.close('all')
    fig = model.grad_cam(images)
    if fig is None:
        fig = plt.gcf()
    st.pyplot(fig)