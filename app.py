import streamlit as st
import pandas as pd
import joblib

model = joblib.load("salary_model.pkl")

st.title("Employee Salary Prediction App")

with st.form("income_form"):
    age = st.number_input("Age", min_value=18, max_value=100)
    workclass = st.selectbox("Workclass", ["Private", "Self-emp-not-inc", "Local-gov", "State-gov", "Federal-gov"])
    education = st.selectbox("Education", ["HS-grad", "Some-college", "Bachelors", "Masters", "11th", "Assoc-acd"])
    educational_num = st.number_input("Education Number", min_value=1, max_value=16)
    marital_status = st.selectbox("Marital Status", ["Never-married", "Married-civ-spouse", "Divorced"])
    occupation = st.selectbox("Occupation", ["Tech-support", "Craft-repair", "Other-service", "Sales", "Exec-managerial", "Machine-op-inspct"])
    relationship = st.selectbox("Relationship", ["Husband", "Not-in-family", "Own-child", "Unmarried"])
    race = st.selectbox("Race", ["White", "Black", "Asian-Pac-Islander", "Amer-Indian-Eskimo"])
    gender = st.selectbox("Gender", ["Male", "Female"])
    capital_gain = st.number_input("Capital Gain", min_value=0)
    capital_loss = st.number_input("Capital Loss", min_value=0)
    hours_per_week = st.number_input("Hours per Week", min_value=1, max_value=100)
    native_country = st.selectbox("Native Country", ["United-States", "India", "Mexico", "Philippines", "Germany"])

    submitted = st.form_submit_button("Predict Income")

if submitted:
    input_df = pd.DataFrame({
        "age": [age],
        "workclass": [workclass],
        "education": [education],
        "educational-num": [educational_num],
        "marital-status": [marital_status],
        "occupation": [occupation],
        "relationship": [relationship],
        "race": [race],
        "gender": [gender],
        "capital-gain": [capital_gain],
        "capital-loss": [capital_loss],
        "hours-per-week": [hours_per_week],
        "native-country": [native_country],
    })

    result = model.predict(input_df)[0]
    st.success(f"Predicted Income: {result}")
