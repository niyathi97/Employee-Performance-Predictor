import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# LOAD MODEL
# -----------------------------
model = joblib.load('models/performance_model.pkl')

# -----------------------------
# PAGE SETTINGS
# -----------------------------
st.set_page_config(page_title="Employee Performance Predictor", layout="centered")

st.title("🚀 Employee Performance Predictor")
st.markdown("### Predict employee performance using AI")

st.write("---")

# -----------------------------
# INPUT SECTION (2 COLUMNS)
# -----------------------------
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=18, max_value=60, value=25)
    experience = st.number_input("Experience (Years)", min_value=0, max_value=40, value=2)
    salary = st.number_input(
        "Salary (₹)",
        min_value=10000,
        max_value=200000,
        step=2000,
        value=20000
    )

with col2:
    training_hours = st.number_input("Training Hours", min_value=0, max_value=100, value=10)

    job_satisfaction = st.slider(
        "Job Satisfaction (1 = Low, 5 = High)",
        min_value=1,
        max_value=5,
        value=3
    )

    satisfaction_labels = {
        1: "Very Low 😞",
        2: "Low",
        3: "Medium",
        4: "High 🙂",
        5: "Very High 😄"
    }

    st.caption(f"Selected: {satisfaction_labels[job_satisfaction]}")

st.write("---")

# -----------------------------
# CATEGORICAL INPUTS
# -----------------------------
gender = st.selectbox("Gender", ["Male", "Female"])
department = st.selectbox("Department", ["HR", "Sales", "IT", "Finance"])
education = st.selectbox("Education", ["Bachelors", "Masters", "PhD"])

# -----------------------------
# ENCODING (MATCH TRAINING)
# -----------------------------
gender = 1 if gender == "Male" else 0

department_map = {
    "HR": 0,
    "Sales": 1,
    "IT": 2,
    "Finance": 3
}

education_map = {
    "Bachelors": 0,
    "Masters": 1,
    "PhD": 2
}

department = department_map[department]
education = education_map[education]

st.write("---")

# -----------------------------
# PREDICTION BUTTON
# -----------------------------
if st.button("🔍 Predict Performance"):

    input_data = pd.DataFrame([{
        'Age': age,
        'Gender': gender,
        'Department': department,
        'Education': education,
        'Experience': experience,
        'Salary': salary,
        'Training_Hours': training_hours,
        'JobSatisfaction': job_satisfaction
    }])

    prediction = model.predict(input_data)[0]

    # -----------------------------
    # INTERPRET RESULT
    # -----------------------------
    if prediction >= 75:
        performance_level = "High Performer 🚀"
        color = "green"
    elif prediction >= 50:
        performance_level = "Average Performer 🙂"
        color = "orange"
    else:
        performance_level = "Low Performer ⚠️"
        color = "red"

    # -----------------------------
    # DISPLAY RESULT
    # -----------------------------
    st.success(f"Predicted Performance Score: {round(prediction, 2)}")

    st.markdown(f"### Performance Level: :{color}[{performance_level}]")