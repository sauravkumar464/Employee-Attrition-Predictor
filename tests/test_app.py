import pandas as pd
import streamlit as st

from app.app import build_input_frame, initialize_defaults


def test_initialize_defaults_sets_expected_values():
    st.session_state.clear()
    initialize_defaults()

    assert st.session_state["age"] == 35
    assert st.session_state["department"] == "Sales"
    assert st.session_state["overtime"] == "No"


def test_build_input_frame_creates_expected_row():
    values = {
        "age": 40,
        "gender": "Female",
        "department": "Research & Development",
        "business_travel": "Travel_Frequently",
        "education": 4,
        "education_field": "Medical",
        "job_role": "Research Scientist",
        "job_satisfaction": 2,
        "work_life_balance": 4,
        "monthly_income": 9000,
        "overtime": "Yes",
        "years_at_company": 8,
        "total_working_years": 12,
        "years_in_current_role": 3,
        "distance_from_home": 6,
        "environment_satisfaction": 4,
        "job_involvement": 2,
        "performance_rating": 4,
        "relationship_satisfaction": 3,
        "stock_option_level": 1,
        "training_times_last_year": 3,
    }

    frame = build_input_frame(values)

    assert isinstance(frame, pd.DataFrame)
    assert frame.loc[0, "Age"] == 40
    assert frame.loc[0, "Department"] == "Research & Development"
    assert frame.loc[0, "MonthlyIncome"] == 9000
