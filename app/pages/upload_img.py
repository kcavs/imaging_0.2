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
    page_title="Image Evaluation",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.title("Image Evaluation")
st.write("Upload the image you want to evaluate")