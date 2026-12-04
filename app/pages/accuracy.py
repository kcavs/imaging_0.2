import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt
from pathlib import Path
import os
import numpy as np
import sys
import pandas as pd
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
  sys.path.insert(0, str(ROOT_DIR))
from model import Model, categorical_focal_loss
from random_set import cum_acc, single_acc

st.set_page_config(
    page_title="Random Test Accuracy",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.title("Random Test Accuracy")

d={"trial #": len(single_acc)+1,"per trial":single_acc, "all trials": cum_acc}
df= pd.DataFrame(data=d)

col1, col2= st.columns(2)
col1.subheader("# of Sucesses")
st.line_chart(
  df,
  x="trial #",
  y=["per trial", "all trials"],
  color=["#FF0000", "#0000FF"]
)



