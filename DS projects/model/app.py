import streamlit as st
import joblib
import pandas as pd

MODEL_PATH = r"C:\Users\ASUS\Desktop\Project\Teen Addiction\model\best_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

st.set_page_config(page_title="Phone Addiction Predictor", page_icon="📱")
st.title("📱 Phone Addiction Level Predictor")

st.subheader("Enter Student Details")

# Six fixed features
daily_usage = st.number_input("Daily Usage Hours", min_value=0.0, max_value=24.0, value=2.0)
sleep = st.number_input("Sleep Hours", min_value=0.0, max_value=15.0, value=7.0)
anxiety = st.number_input("Anxiety Level (0-10)", min_value=0, max_value=10, value=5)
academic = st.number_input("Academic Performance (0-100)", min_value=0, max_value=100, value=75)
age = st.number_input("Age", min_value=5, max_value=25, value=16)
gender = st.selectbox("Gender", ["Male", "Female", "Other"])

# Predict
if st.button("Predict Addiction Level"):
    df = pd.DataFrame([{
        "Daily_Usage_Hours": daily_usage,
        "Sleep_Hours": sleep,
        "Anxiety_Level": anxiety,
        "Academic_Performance": academic,
        "Age": age,
        "Gender": gender
    }])

    try:
        pred = model.predict(df)[0]
        st.success(f"Predicted Addiction Level: **{pred}**")

        # Probability chart
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(df)[0]
            st.write("Prediction Confidence:")
            st.write(pd.DataFrame({
                "Class": model.classes_,
                "Probability": proba
            }))

    except Exception as e:
        st.error(f"Prediction failed: {e}")
