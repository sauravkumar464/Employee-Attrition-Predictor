# Phase 7: Model Saving with Joblib

## Why We Save the Model
The trained model is saved so it can be reused later without retraining. This is important for deployment, testing, and real-world use.

## Files Saved
- best_model.joblib: the trained machine learning classifier.
- preprocessor.joblib: the preprocessing transformer used for encoding and scaling.
- train_test_split.joblib: the train/test split artifacts used during experimentation.
- model_metadata.joblib: a small file describing the saved artifacts.

## Why Each File Matters
- The model file is used to make predictions.
- The preprocessor is needed to transform new input data in the same way as training data.
- The train/test split artifact helps track the data used for evaluation.
