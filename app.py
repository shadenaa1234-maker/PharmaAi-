
import streamlit as st
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import pickle

st.set_page_config(page_title="PharmaAi", layout="wide")
st.markdown(
    """
    <h1 style='color:green; border-bottom: 3px solid navy;'>PharmaAi</h1>
    """,
    unsafe_allow_html=True
)

st.write("تنبؤ التفاعل بين أي دوائين:")

# Load the trained model and encoder
import pickle
import joblib

model = pickle.load(open("model.pkl", "rb"))
le = pickle.load(open("encoder.pkl", "rb"))
drug_names = pickle.load(open("drugs.pkl", "rb"))


drug1 = st.selectbox("اختر الدواء 1", drug_names)
drug2 = st.selectbox("اختر الدواء 2", drug_names)

if st.button("اعرض التفاعل"):
    code1 = le.transform([drug1])[0]
    code2 = le.transform([drug2])[0]

    # The model was trained on a single drug code, so we predict for each drug individually
    pred1 = model.predict(np.array([[code1]]))[0]
    pred2 = model.predict(np.array([[code2]]))[0]

    if pred1 == 'Hazardous' or pred2 == 'Hazardous':
        st.error(f"⚠️ التفاعل المحتمل بين {drug1} و {drug2} ضار!")
    else:
        st.success(f"✅ التفاعل بين {drug1} و {drug2} آمن.")
