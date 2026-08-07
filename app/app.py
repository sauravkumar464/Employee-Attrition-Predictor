"""Streamlit web app for employee attrition prediction."""

from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"

st.set_page_config(page_title="Employee Attrition Prediction", page_icon="📊", layout="wide")

st.title("Employee Attrition Prediction System")
st.markdown("Enter employee details to estimate whether the employee is likely to stay or leave.")


@st.cache_resource
def load_artifacts():
    """Load the trained model and preprocessing pipeline."""
    model = joblib.load(MODEL_DIR / "best_model.joblib")
    preprocessor = joblib.load(MODEL_DIR / "preprocessor.joblib")
    return model, preprocessor


def initialize_defaults() -> None:
    """Initialize form defaults so repeated predictions work reliably."""
    defaults = {
        "age": 35,
        "gender": "Male",
        "department": "Sales",
        "business_travel": "Travel_Rarely",
        "education": 3,
        "education_field": "Life Sciences",
        "job_role": "Sales Executive",
        "job_satisfaction": 3,
        "work_life_balance": 3,
        "monthly_income": 6500,
        "overtime": "No",
        "years_at_company": 7,
        "total_working_years": 10,
        "years_in_current_role": 4,
        "distance_from_home": 10,
        "environment_satisfaction": 3,
        "job_involvement": 3,
        "performance_rating": 3,
        "relationship_satisfaction": 3,
        "stock_option_level": 0,
        "training_times_last_year": 2,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def build_input_frame(values: dict) -> pd.DataFrame:
    """Create a DataFrame from the Streamlit form inputs."""
    data = {
        "Age": values["age"],
        "Gender": values["gender"],
        "Department": values["department"],
        "BusinessTravel": values["business_travel"],
        "Education": values["education"],
        "EducationField": values["education_field"],
        "JobRole": values["job_role"],
        "JobSatisfaction": values["job_satisfaction"],
        "WorkLifeBalance": values["work_life_balance"],
        "MonthlyIncome": values["monthly_income"],
        "OverTime": values["overtime"],
        "YearsAtCompany": values["years_at_company"],
        "TotalWorkingYears": values["total_working_years"],
        "YearsInCurrentRole": values["years_in_current_role"],
        "DistanceFromHome": values["distance_from_home"],
        "EnvironmentSatisfaction": values["environment_satisfaction"],
        "JobInvolvement": values["job_involvement"],
        "PerformanceRating": values["performance_rating"],
        "RelationshipSatisfaction": values["relationship_satisfaction"],
        "StockOptionLevel": values["stock_option_level"],
        "TrainingTimesLastYear": values["training_times_last_year"],
    }
    return pd.DataFrame([data])


def predict_attrition(model, preprocessor, frame: pd.DataFrame):
    """Transform input data and generate predictions with probability output."""
    processed = preprocessor.transform(frame)
    probability = model.predict_proba(processed)[0][1]
    prediction = "Leave" if probability >= 0.5 else "Stay"
    return prediction, probability


initialize_defaults()

with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", min_value=18, max_value=70, value=st.session_state.age, key="age")
        gender = st.selectbox("Gender", ["Male", "Female"], index=["Male", "Female"].index(st.session_state.gender), key="gender")
        department = st.selectbox("Department", ["Sales", "Research & Development", "Human Resources"], index=["Sales", "Research & Development", "Human Resources"].index(st.session_state.department), key="department")
        business_travel = st.selectbox("BusinessTravel", ["Travel_Rarely", "Travel_Frequently", "Non-Travel"], index=["Travel_Rarely", "Travel_Frequently", "Non-Travel"].index(st.session_state.business_travel), key="business_travel")
        education = st.selectbox("Education", [1, 2, 3, 4, 5], index=[1, 2, 3, 4, 5].index(st.session_state.education), key="education")
        education_field = st.selectbox("EducationField", ["Life Sciences", "Medical", "Marketing", "Technical Degree", "Other"], index=["Life Sciences", "Medical", "Marketing", "Technical Degree", "Other"].index(st.session_state.education_field), key="education_field")
        job_role = st.selectbox("JobRole", ["Sales Executive", "Research Scientist", "Laboratory Technician", "Manager", "Healthcare Representative"], index=["Sales Executive", "Research Scientist", "Laboratory Technician", "Manager", "Healthcare Representative"].index(st.session_state.job_role), key="job_role")
        job_satisfaction = st.selectbox("Job Satisfaction", [1, 2, 3, 4, 5], index=[1, 2, 3, 4, 5].index(st.session_state.job_satisfaction), key="job_satisfaction")
        work_life_balance = st.selectbox("Work-Life Balance", [1, 2, 3, 4, 5], index=[1, 2, 3, 4, 5].index(st.session_state.work_life_balance), key="work_life_balance")
    with col2:
        monthly_income = st.number_input("Monthly Income", min_value=1000, max_value=20000, value=st.session_state.monthly_income, key="monthly_income")
        overtime = st.selectbox("Overtime", ["Yes", "No"], index=["Yes", "No"].index(st.session_state.overtime), key="overtime")
        years_at_company = st.number_input("Years at Company", min_value=0, max_value=40, value=st.session_state.years_at_company, key="years_at_company")
        total_working_years = st.number_input("Total Working Years", min_value=0, max_value=40, value=st.session_state.total_working_years, key="total_working_years")
        years_in_current_role = st.number_input("Years in Current Role", min_value=0, max_value=20, value=st.session_state.years_in_current_role, key="years_in_current_role")
        distance_from_home = st.number_input("Distance From Home", min_value=1, max_value=30, value=st.session_state.distance_from_home, key="distance_from_home")
        environment_satisfaction = st.selectbox("Environment Satisfaction", [1, 2, 3, 4, 5], index=[1, 2, 3, 4, 5].index(st.session_state.environment_satisfaction), key="environment_satisfaction")
        job_involvement = st.selectbox("Job Involvement", [1, 2, 3, 4, 5], index=[1, 2, 3, 4, 5].index(st.session_state.job_involvement), key="job_involvement")
        performance_rating = st.selectbox("Performance Rating", [3, 4, 5], index=[3, 4, 5].index(st.session_state.performance_rating), key="performance_rating")
        relationship_satisfaction = st.selectbox("Relationship Satisfaction", [1, 2, 3, 4, 5], index=[1, 2, 3, 4, 5].index(st.session_state.relationship_satisfaction), key="relationship_satisfaction")
        stock_option_level = st.selectbox("Stock Option Level", [0, 1, 2, 3], index=[0, 1, 2, 3].index(st.session_state.stock_option_level), key="stock_option_level")
        training_times_last_year = st.selectbox("Training Times Last Year", [0, 1, 2, 3, 4, 5], index=[0, 1, 2, 3, 4, 5].index(st.session_state.training_times_last_year), key="training_times_last_year")

    submitted = st.form_submit_button("Predict")

if submitted:
    try:
        model, preprocessor = load_artifacts()
        values = {
            "age": age,
            "gender": gender,
            "department": department,
            "business_travel": business_travel,
            "education": education,
            "education_field": education_field,
            "job_role": job_role,
            "job_satisfaction": job_satisfaction,
            "work_life_balance": work_life_balance,
            "monthly_income": monthly_income,
            "overtime": overtime,
            "years_at_company": years_at_company,
            "total_working_years": total_working_years,
            "years_in_current_role": years_in_current_role,
            "distance_from_home": distance_from_home,
            "environment_satisfaction": environment_satisfaction,
            "job_involvement": job_involvement,
            "performance_rating": performance_rating,
            "relationship_satisfaction": relationship_satisfaction,
            "stock_option_level": stock_option_level,
            "training_times_last_year": training_times_last_year,
        }
        frame = build_input_frame(values)
        prediction, probability = predict_attrition(model, preprocessor, frame)
        st.success(f"Prediction: {prediction}")
        st.metric("Probability of Leaving", f"{probability * 100:.2f}%")

        if prediction == "Leave":
            st.warning("The employee appears at risk of leaving. HR should review satisfaction, workload, and growth opportunities.")
        else:
            st.info("The employee appears likely to stay. Continue supporting engagement and retention efforts.")
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
