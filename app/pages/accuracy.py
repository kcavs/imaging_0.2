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
sys.path.append('/Users/kcavalli/Library/CloudStorage/OneDrive-SouthOrangetownCentralSchoolDistrict/Image Classification/imaging_0.2/app/pages')
single_acc = st.session_state.get("single_acc", [])
cum_acc = st.session_state.get("cum_acc", [])


st.set_page_config(
    page_title="Random Test Accuracy",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.title("Random Test Accuracy")

col1, col2= st.columns(2)

df= pd.DataFrame({"trial #": range(1, len(single_acc)+1), "per trial": single_acc})
with col1:
    st.subheader("# of Sucesses")
    st.line_chart(
    df,
    x="trial #",
    y="per trial",
    color="#FF59F1"
    )
    con1= st.container(horizontal_alignment= "center")
    with con1:
        st.table(df, width= "content", height= "content")

ps_acc=[]
cs_acc=[]
for i in range(len(single_acc)):
   ps_acc.append((single_acc[i]/10)*100)
for i in range(len(cum_acc)):
   cs_acc.append((cum_acc[i]/(10*(i+1)))*100)
pdf= pd.DataFrame({"trial #": range(1, len(single_acc)+1), "trial %": ps_acc, "all %": cs_acc})
with col2:
    st.subheader("'%' of Sucesses")
    st.line_chart(
    pdf,
    x="trial #",
    y=["trial %", "all %"],
    color=["#FF59F1", "#50D4CF"]
    )
    con2= st.container(horizontal_alignment= "center")
    with con2:
        st.table(pdf, width= "content", height="content")
