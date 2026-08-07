# Installation Guide

## Step 1: Install Python
Install Python 3.10 or later.

## Step 2: Create a Virtual Environment
python -m venv venv
venv\Scripts\activate

## Step 3: Install Dependencies
pip install -r requirements.txt

## Step 4: Run the Project
python scripts/phase4_preprocessing.py
python scripts/phase5_modeling.py
streamlit run app/app.py
