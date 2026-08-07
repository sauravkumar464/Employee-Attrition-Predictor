# Phase 9: AWS Integration

## 1. Overview
Amazon Web Services can be used to host, train, and deploy the employee attrition prediction system in a professional production-style workflow.

## 2. AWS Architecture

```mermaid
flowchart LR
    A[User] --> B[Streamlit App]
    B --> C[Amazon S3]
    C --> D[Amazon SageMaker]
    D --> E[Model Endpoint]
    E --> B
```

## 3. Step-by-Step AWS Workflow
1. Upload the dataset to Amazon S3.
2. Train the model in Amazon SageMaker.
3. Save the trained model to S3.
4. Deploy the model as an endpoint.
5. Connect the Streamlit app to the endpoint.
6. Deploy the Streamlit app on Amazon EC2.

## 4. S3 Upload Process
- Create an S3 bucket.
- Upload the employee dataset CSV file.
- Store the trained model artifacts in the bucket.

## 5. SageMaker Training Process
- Create a training job.
- Use a Python training script.
- Store the model output in S3.

## 6. Model Deployment
- Deploy the trained model as a SageMaker endpoint.
- Use the endpoint URL inside the application.

## 7. EC2 Deployment for Streamlit
- Launch an Ubuntu EC2 instance.
- Install Python, pip, and Streamlit.
- Upload the project files.
- Run the app using:
  - streamlit run app.py

## 8. Why AWS Is Useful
AWS provides scalability, security, and professional deployment for machine learning projects.
