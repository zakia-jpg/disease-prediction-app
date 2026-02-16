import streamlit as st
import pandas as pd
import joblib

# Load model and encoder
model = joblib.load("best_model.pkl")
le = joblib.load("label_encoder.pkl")

# Load dataset
df = pd.read_csv("disease_prediction_dataset_7000_clean.csv")

# Use exact features used during training
symptom_columns = model.feature_names_in_

st.title("🩺 Disease Prediction System")

# Sidebar Login
st.sidebar.header("User Login")

name = st.sidebar.text_input("Name")
email = st.sidebar.text_input("Email")
age = st.sidebar.number_input("Age", 1, 120)

if name and email and age:

    st.success(f"Welcome {name}! Login Successful ✅")

    st.header("Select Your Symptoms")

    selected_symptoms = []

    for symptom in symptom_columns:
        if st.checkbox(symptom):
            selected_symptoms.append(symptom)

    if st.button("Predict Disease"):

        input_data = [1 if col in selected_symptoms else 0 for col in symptom_columns]

        prediction = model.predict([input_data])

        # Convert encoded number back to disease name
        disease_name = le.inverse_transform(prediction)[0]

        st.subheader("Predicted Disease:")
        st.success(disease_name)

        # Show Precaution
        precaution_text = df[df["disease"] == disease_name]["precaution"].values

        st.subheader("Precautions:")
        if len(precaution_text) > 0:
            st.info(precaution_text[0])
        else:
            st.info("Consult a doctor for proper medical advice.")

else:
    st.warning("Please enter Name, Email and Age to continue.")