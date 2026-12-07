import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt
from pathlib import Path
import os
import numpy as np
from model import Model, categorical_focal_loss

#run with streamlit run app.py

st.set_page_config(
    page_title="Lung Cancer Classification",
    layout="wide",
    initial_sidebar_state="expanded",
)

def home():
    st.title("Lung Cancer Classification")
    st.subheader("Test:")
    if st.button("Test a Random Dataset", use_container_width=True, type="primary"):
        st.switch_page(random_page)
    if st.button("Upload an Image to Test", use_container_width=True, type="primary"):
            st.switch_page(upload_page)
    st.subheader("Statistics:")
    if st.button("Check Accuracy", use_container_width=True, type="primary"):
                st.switch_page(accuracy_page)
home_page = st.Page(home, title="Home", default=True)
random_page = st.Page("app/pages/random_set.py", title="Random Dataset")
upload_page = st.Page("app/pages/upload_img.py", title="Uploaded Image")
accuracy_page=st.Page("app/pages/accuracy.py", title="View Accuracy")

pg = st.navigation([home_page, random_page, upload_page, accuracy_page])
pg.run()
