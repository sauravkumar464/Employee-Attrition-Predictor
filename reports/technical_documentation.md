# Technical Documentation

## Overview
This project implements an employee attrition prediction workflow using machine learning.

## Components
- Data collection and preprocessing
- Model training and comparison
- Explainability using feature importance plotting
- Streamlit deployment
- AWS deployment notes

## Data Flow
1. Raw data is loaded.
2. Missing values and categorical variables are handled.
3. Features are scaled and encoded.
4. Models are trained and evaluated.
5. The best model is saved with joblib.
6. The Streamlit app uses the saved artifacts for prediction.
