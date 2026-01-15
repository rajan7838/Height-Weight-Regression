import pickle
import numpy as np
import streamlit as st

# Load trained model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# Load scaler
with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

st.title("Height Prediction App")
st.write("Predict height using Linear Regression")

weight = st.number_input("Enter weight (kg)", min_value=1.0, step=0.5)

if st.button("Predict Height"):
    weight_scaled = scaler.transform([[weight]])
    height_pred = model.predict(weight_scaled)
    st.success(f"Predicted Height: {height_pred[0]:.2f} cm")