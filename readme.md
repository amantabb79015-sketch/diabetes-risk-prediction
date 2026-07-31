# Diabetes Risk Prediction System

## Project Overview
This is a Machine Learning project that predicts the likelihood of a patient having diabetes based on their medical vitals. It uses the Pima Indians Diabetes Dataset to train three different classification models and automatically selects the most accurate one for predictions.

## Features
- **Data Preprocessing:** Automatic handling of missing values (zero values in Glucose, BMI, etc. are replaced with column means) and Feature Scaling (`StandardScaler`).
- **Auto Model Selection:** Compares Logistic Regression, Decision Tree, and Random Forest, deploying the one with the highest accuracy.
- **Interactive Web UI:** Built with Streamlit for a seamless user experience.
- **Visualizations:** Generates Correlation Heatmaps, Feature Importance charts, and distribution graphs.
- **Prediction History:** Saves user inputs and predictions locally with a timestamp for future reference.

## Technologies Used
- Python
- Pandas & NumPy
- Scikit-learn (Machine Learning)
- Matplotlib & Seaborn (Data Visualization)
- Streamlit (Web Application Framework)

## Dataset Information
- **Source:** Pima Indians Diabetes Dataset
- **Target Variable:** `Outcome` (0 = Negative, 1 = Positive)
- **Features:** Pregnancies, Glucose, Blood Pressure, Skin Thickness, Insulin, BMI, Diabetes Pedigree Function, Age.

## Installation Steps

1. **Navigate to your project folder:**
   ```bash
   cd Diabetes-Prediction