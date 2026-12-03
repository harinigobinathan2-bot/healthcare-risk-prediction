# Healthcare Data Cleaning and High-Risk Patient Prediction Using Machine Learning

An end-to-end Data Analytics and Machine Learning project that demonstrates healthcare data cleaning, exploratory data analysis, model comparison, and an interactive Streamlit application.

## Project Overview

This project focuses on analysing healthcare patient records and developing a machine learning classification system to identify records associated with adverse outcomes.

The project covers the complete workflow, from preparing raw data to developing and deploying an interactive prediction application.

Dataset size: 10,000 records after cleaning

## Project Objectives

- Clean and preprocess healthcare data.
- Identify missing values, duplicates, inconsistencies, and unusual values.
- Perform Exploratory Data Analysis (EDA).
- Prepare relevant features for machine learning.
- Compare multiple classification algorithms.
- Develop an interactive Streamlit application.

## Dataset Description

The project uses a synthetic healthcare dataset containing 10,000 patient records after cleaning.

The dataset includes information such as:

- Patient demographics
- Medical conditions and severity
- Medication and treatment adherence
- Number of visits
- Blood pressure
- Heart rate
- Cholesterol
- BMI
- Recorded patient outcomes

## Target Variable

The target variable is "adverse_outcome".

- 0: Recovered or Stable
- 1: Deteriorated or Deceased

The model estimates the likelihood of the adverse-outcome class. It does not predict death specifically.

## Data Cleaning and Preprocessing

The following activities were performed:

- Identified and removed duplicate records.
- Standardised inconsistent categorical values.
- Handled missing values.
- Checked numerical values for unusual ranges and outliers.
- Converted categorical variables into machine-readable formats.
- Prepared the dataset for model training.

## Exploratory Data Analysis

EDA was performed to understand patient characteristics and recorded outcome distributions.

The analysis explored:

- Age distribution
- Gender distribution
- Medical conditions
- Patient severity
- Medication patterns
- Recorded patient outcomes
- Clinical measurements

## Machine Learning Models

Three classification algorithms were trained and evaluated:

1. Logistic Regression
2. Random Forest
3. Support Vector Machine (SVM)

The models were compared using:

- Accuracy
- Precision
- Recall
- F1-score

## Model Performance

Model| Accuracy| Precision| Recall| F1-score|
|---|---:|---:|---:|---:|
|Logistic Regression| 93.2%| 90.5%| 87.8%| 89.1%|
|Random Forest| 90.8%| 88.0%| 82.1%| 85.0%|
|SVM| 92.5%| 85.7%| 92.0%| 88.7%|

Logistic Regression was selected for the application based on its overall test performance and highest F1-score among the three evaluated models. SVM achieved the highest recall.

## Streamlit Application

The project includes three interactive sections:

1. Risk Prediction

- Enter patient details and clinical measurements.
- Generate an adverse-outcome classification.
- View the estimated probability.
- Review the model's prediction explanation.

2. Analytics Dashboard

- Explore patient records through interactive charts.
- View demographic and clinical summaries.
- Analyse recorded outcome patterns.

3. Model Performance

- Compare Logistic Regression, Random Forest, and SVM.
- View accuracy, precision, recall, and F1-score.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Plotly
- Joblib
- Git and GitHub

## Project Structure

- *.streamlit/*
  - config.toml
- *datasets/*
  - cleaned_healthcare_dataset.csv
  - full_dataset.csv
  - notebooks/
    - analysis.ipynb
- *outputs/*
  - charts/
- *src/*
  - app.py
  - model.py
- README.md
- requirements.txt


## How to Run the Project Locally
Step 1: Clone the repository
git clone 
https://github.com/harinigobinathan2-bot/healthcare-risk-prediction.git

Step 2: Navigate to the project folder
cd healthcare-risk-prediction

Step 3: Install dependencies
pip install -r requirements.txt

Step 4: Run the Streamlit application
streamlit run src/app.py

## Live Application
[Open Healthcare Risk Prediction System](https://healthcare-risk-prediction-hg.streamlit.app)

## GitHub Repository
[View Source Code on GitHub](https://github.com/harinigobinathan2-bot/healthcare-risk-prediction)

## Limitations and Disclaimer

This project is developed for academic and educational demonstration using synthetic healthcare data.

The model has not been clinically validated and must not be used for real patient-care decisions, medical diagnosis, or treatment recommendations.

Real-world healthcare use would require genuine longitudinal patient data, independent validation, fairness evaluation, and clinical oversight.

## Conclusion
This project demonstrates an end-to-end application of Data Analytics and Machine Learning, combining data cleaning, exploratory analysis, classification algorithms, model evaluation, and interactive application development.
