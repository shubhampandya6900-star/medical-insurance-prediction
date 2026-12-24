import streamlit as st
import pandas as pd
import joblib

# Load our trained machine learning model
model = joblib.load("insurance_model.pkl")
model_columns = joblib.load("model_columns.pkl")

# Website heading
st.title("Medical Insurance Cost Prediction")

st.write("Enter your details to predict insurance charges.")

# Take input from the user
age = st.number_input("Age", min_value=18, max_value=100, value=30)

sex = st.selectbox("Sex", ["male", "female"])

bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=27.9)

children = st.number_input("Number of Children", min_value=0, max_value=10, value=1)

smoker = st.selectbox("Smoker", ["yes", "no"])

region = st.selectbox(
    "Region",
    ["northeast", "northwest", "southeast", "southwest"]
)

# Predict button
if st.button("Predict Insurance Charges"):

    input_data = pd.DataFrame({
        "age": [age],
        "sex": [1 if sex == "male" else 0],
        "bmi": [bmi],
        "children": [children],
        "smoker": [1 if smoker == "yes" else 0],
        "region": [region]
    })

    # Convert region into numerical columns
    input_data = pd.get_dummies(
        input_data,
        columns=["region"],
        drop_first=True,
        dtype=int
    )

    # Match columns with the trained model
    input_data = input_data.reindex(
        columns=model_columns,
        fill_value=0
    )

    # Predict insurance charges
    prediction = model.predict(input_data)

    st.success(
        f"Estimated Insurance Charges: ${prediction[0]:,.2f}"
    )

    st.caption("This is an educational prediction, not an actual insurance quote.")