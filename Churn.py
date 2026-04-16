# Import Liraries

import pandas as pd
import numpy as np
import streamlit as st
import tensorflow as tf
import pickle

from sklearn.preprocessing import OneHotEncoder, LabelEncoder, StandardScaler
from keras.models import load_model

# Load The Train Model 

Model = load_model('Model.keras')

# load The Preprocessing

with open('Preprocessor.pkl','rb') as file:
    Preprocessor = pickle.load(file)

# streamlit page setup

st.set_page_config(page_title = 'Customer Churn Prediction')

st.header("Customer Churn Prediction")
st.caption("Built a Customer Churn Prediction Model using Deep Learning / ANN")

# Input Ui Streamlit

col1,col2 = st.columns(2)

with col1:

    CreditScore = st.number_input('CreditScore',max_value = 1000, min_value = 300, value = 600, step = 50)
    Geography = st.selectbox('Geography',['France','Spain','Germany'])
    Gender = st.selectbox('Gender',['Male','Female'])
    Age = st.number_input('Age',max_value = 100, min_value = 18, value = 35, step = 1)
    Tenure = st.number_input('Tenure', max_value = 10, min_value = 0, value = 2, step = 1)

with col2:

    Balance = st.number_input('Balance', max_value = 300000, min_value = 0, value = 150000, step = 10000)
    NumOfProducts =  st.number_input('NumOfProducts', max_value = 5, min_value = 0, value = 3, step = 1)
    HasCrCard = st.selectbox('HasCrCard',[0,1])
    IsActiveMember = st.selectbox('IsActiveMember',[0,1])
    EstimatedSalary = st.number_input('EstimatedSalary',max_value = 200000, min_value = 0, value = 50000, step = 10000)

# Input User

User_Input = pd.DataFrame({
    "CreditScore" : [CreditScore],
    "Geography" : [Geography],
    "Gender" : [Gender],
    "Age" : [Age],
    "Tenure" : [Tenure],
    "Balance" : [Balance],
    "NumOfProducts" : [NumOfProducts],
    "HasCrCard" : [HasCrCard],
    "IsActiveMember" : [IsActiveMember],
    "EstimatedSalary" : [EstimatedSalary],
})

User_Preprocessor = Preprocessor.transform(User_Input)

st.divider()

# Prediction

button = st.button("Try Prediction")

if button:
    Prediction = Model.predict(User_Preprocessor)[0][0]
    
    if Prediction >=0.5:
        st.error(f"Customer Churn Probability High : {Prediction}")

    else:
        st.success(f"Customer Churn Probability Low : {Prediction}")

st.subheader("User Input Details")

# User Input Details
if button:
    st.write(User_Input)