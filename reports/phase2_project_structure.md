# Phase 2: Project Structure

## Professional Folder Structure
employee-attrition-project/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_modeling.ipynb
├── models/
│   ├── model.joblib
│   ├── encoder.joblib
│   └── scaler.joblib
├── app/
│   └── app.py
├── images/
├── reports/
├── requirements.txt
├── README.md
└── main.py

## Purpose of Each Folder
- data/: Stores datasets used for training and testing.
- data/raw/: Raw dataset downloaded from the source.
- data/processed/: Cleaned and prepared data after preprocessing.
- notebooks/: Stores step-by-step analysis and modeling notebooks.
- models/: Stores trained machine learning artifacts.
- app/: Contains the Streamlit web interface.
- images/: Stores graphs, charts, and architecture images.
- reports/: Stores documentation and presentation materials.
- requirements.txt/: Lists all Python libraries needed.
- README.md/: Gives an overview of the project.
- main.py/: Main entry point for running the project.

## Why This Structure Is Useful
A professional folder structure makes the project easier to understand, maintain, and present. It also helps other developers follow the workflow clearly.
