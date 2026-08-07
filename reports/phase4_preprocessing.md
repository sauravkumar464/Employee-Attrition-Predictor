# Phase 4: Data Preprocessing

## Why Preprocessing Is Important
Preprocessing prepares the raw data so machine learning models can learn properly. It helps improve model performance and prevents errors caused by missing values or categorical text data.

## Steps Performed
1. Label Encoding
   - The target variable was converted into numerical values for classification.
2. One-Hot Encoding
   - Categorical features were converted into numeric form so the model can understand them.
3. Feature Scaling
   - Numeric features were standardized to ensure all values are on a similar scale.
4. Feature Selection
   - A simple correlation-based filter was used to keep the most useful predictors.
5. Train/Test Split
   - The data was split into training and testing sets to evaluate the model fairly.

## Why Each Step Is Needed
- Encoding is needed because machine learning models cannot directly understand text categories.
- Scaling helps models like logistic regression and SVM perform better.
- Feature selection removes weak or unnecessary features and improves model clarity.
- Train/test splitting helps check whether the model can generalize to new data.
