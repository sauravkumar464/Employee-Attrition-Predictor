# Employee Attrition Prediction System

This project predicts whether an employee is likely to stay or leave the company using machine learning.

## Project Overview
The system uses employee-related information such as age, department, monthly income, overtime, job satisfaction, and tenure to predict attrition.

## Features
- Data preprocessing and feature engineering
- Machine learning classification models
- Explainability and feature importance insights
- Streamlit web interface
- AWS deployment documentation

## Project Structure
- data/: Raw and processed datasets
- notebooks/: Analysis and modeling notebooks
- models/: Trained models and preprocessing artifacts
- app/: Streamlit web application
- images/: Graphs and plots
- reports/: Documentation and phase reports
- scripts/: Python scripts for each project phase

## Installation
1. Create a Python environment.
2. Install dependencies using:
   pip install -r requirements.txt
3. Run the preprocessing script:
   python scripts/phase4_preprocessing.py
4. Run the modeling script:
   python scripts/phase5_modeling.py
5. Launch the app:
   streamlit run app/app.py

## Usage
Open the Streamlit app, fill in the employee details, and click Predict.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- XGBoost
- Streamlit
- Joblib
- AWS S3 and SageMaker
