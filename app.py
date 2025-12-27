import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Load trained models
lasso_model=pickle.load(open('model/lasso.pkl', 'rb'))
scaler_model=pickle.load(open('model/scaler.pkl', 'rb'))

# Streamlit UI
st.set_page_config(page_title="Predict Yearly Amount Spent", layout="centered")
st.title("💳 Yearly Amount spend")

st.markdown("Enter the following details to predict Yearly Amount Spend")

# Input fields 		
TimeonApp = st.number_input("Time on App", min_value=08.0, max_value=15.0, value=12.0)
TimeonWebsite = st.number_input("Time on Website", min_value=33.0, max_value=40.0, value=37.0)
LengthofMembership = st.number_input("Length of Membership", min_value=0.2, max_value=6.9, value=3.5)

#prediction
if st.button("Predict Yearly Amount Spend"):
    input_data=np.array([[TimeonApp,TimeonWebsite,LengthofMembership]])
    scaled_data=scaler_model.transform(input_data)
    prediction=lasso_model.predict(scaled_data)
    st.success(f"🔥 Predicted Yearlt Amount is:{prediction[0]:.2f}")


