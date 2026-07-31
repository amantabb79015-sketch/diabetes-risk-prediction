import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
import datetime

# --- Page Config ---
st.set_page_config(page_title="Diabetes Risk Prediction", layout="wide")

# --- Load Model, Scaler, and Data ---
@st.cache_resource
def load_assets():
    try:
        with open('model.pkl', 'rb') as f:
            model_data = pickle.load(f)
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        df = pd.read_csv('diabetes.csv')
        return model_data['model'], model_data['name'], scaler, df
    except Exception as e:
        st.error("Assets not found. Please run train_model.py first!")
        return None, None, None, None

model, model_name, scaler, df = load_assets()

# --- Helper Function for History ---
def save_prediction(input_data, risk_status, probability):
    input_data['Prediction'] = risk_status
    input_data['Confidence (%)'] = round(probability, 2)
    input_data['Timestamp'] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    history_file = 'prediction_history.csv'
    hist_df = pd.DataFrame([input_data])
    
    if os.path.exists(history_file):
        hist_df.to_csv(history_file, mode='a', header=False, index=False)
    else:
        hist_df.to_csv(history_file, index=False)

# --- UI Setup ---
st.title("🩺 Diabetes Risk Prediction System")
st.write("Enter your medical details below to predict the risk of diabetes.")

# Create Tabs
tab1, tab2, tab3 = st.tabs(["🔮 Prediction", "📊 Data Visualization", "📜 Prediction History"])

# ================= TAB 1: PREDICTION =================
with tab1:
    st.subheader("Patient Vitals Input")
    
    # Reset button logic using session state
    if 'reset' not in st.session_state:
        st.session_state.reset = False

    def trigger_reset():
        st.session_state.reset = True

    if st.session_state.reset:
        st.session_state.clear()
        st.session_state.reset = False
        
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=0, step=1)
            glucose = st.number_input("Glucose Level", min_value=0.0, max_value=300.0, value=120.0)
            blood_pressure = st.number_input("Blood Pressure", min_value=0.0, max_value=200.0, value=70.0)
            skin_thickness = st.number_input("Skin Thickness", min_value=0.0, max_value=100.0, value=20.0)
            
        with col2:
            insulin = st.number_input("Insulin Level", min_value=0.0, max_value=1000.0, value=79.0)
            bmi = st.number_input("BMI (Body Mass Index)", min_value=0.0, max_value=100.0, value=25.0)
            dpf = st.number_input("Diabetes Pedigree Function", min_value=0.000, max_value=3.000, value=0.500, format="%.3f")
            age = st.number_input("Age", min_value=1, max_value=120, value=25, step=1)
            
        submit_button = st.form_submit_button("Predict Risk")
        
    st.button("Reset Form", on_click=trigger_reset)

    if submit_button and model is not None:
        # Input validation
        if glucose == 0 or blood_pressure == 0 or bmi == 0:
            st.warning("⚠️ Warning: Glucose, Blood Pressure, and BMI generally cannot be zero. Please check your inputs.")
            
        # Format input for prediction
        input_dict = {
            'Pregnancies': pregnancies, 'Glucose': glucose, 'BloodPressure': blood_pressure,
            'SkinThickness': skin_thickness, 'Insulin': insulin, 'BMI': bmi,
            'DiabetesPedigreeFunction': dpf, 'Age': age
        }
        
        input_df = pd.DataFrame([input_dict])
        
        # Scale the data
        input_scaled = scaler.transform(input_df)
        
        # Prediction
        prediction = model.predict(input_scaled)[0]
        prediction_proba = model.predict_proba(input_scaled)[0]
        
        confidence = max(prediction_proba) * 100
        
        st.markdown("---")
        st.subheader("Results")
        
        if prediction == 1:
            st.error(f"### Prediction: High Risk ⚠️")
            risk_text = "High Risk"
            st.write("**Health Recommendation:** Please consult a healthcare professional for a formal diagnosis and personalized advice regarding diet and exercise.")
        else:
            st.success(f"### Prediction: Low Risk ✅")
            risk_text = "Low Risk"
            st.write("**Health Recommendation:** Maintain a healthy lifestyle, balanced diet, and regular physical activity to keep your risk low.")
            
        st.info(f"**Selected Machine Learning Model:** {model_name}")
        st.write(f"**Prediction Probability (Confidence):** {confidence:.2f}%")
        
        # Save to history
        save_prediction(input_dict, risk_text, confidence)

# ================= TAB 2: VISUALIZATIONS =================
with tab2:
    st.subheader("Dataset Visualizations")
    if df is not None:
        col1, col2 = st.columns(2)
        
        # 1. Target Distribution
        with col1:
            st.write("**Diabetes Outcome Count**")
            fig1, ax1 = plt.subplots(figsize=(5,4))
            sns.countplot(x='Outcome', data=df, palette='viridis', ax=ax1)
            ax1.set_xticklabels(['Negative (0)', 'Positive (1)'])
            st.pyplot(fig1)
            
        # 2. Age Distribution
        with col2:
            st.write("**Age Distribution**")
            fig2, ax2 = plt.subplots(figsize=(5,4))
            sns.histplot(df['Age'], bins=20, kde=True, color='skyblue', ax=ax2)
            st.pyplot(fig2)
            
        col3, col4 = st.columns(2)
        
        # 3. Glucose Distribution
        with col3:
            st.write("**Glucose Level Distribution**")
            fig3, ax3 = plt.subplots(figsize=(5,4))
            sns.histplot(df['Glucose'], bins=20, kde=True, color='orange', ax=ax3)
            st.pyplot(fig3)
            
        # 4. BMI Distribution
        with col4:
            st.write("**BMI Distribution**")
            fig4, ax4 = plt.subplots(figsize=(5,4))
            sns.histplot(df['BMI'], bins=20, kde=True, color='green', ax=ax4)
            st.pyplot(fig4)

        # 5. Correlation Heatmap
        st.write("**Correlation Heatmap**")
        fig5, ax5 = plt.subplots(figsize=(10, 6))
        sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f", ax=ax5)
        st.pyplot(fig5)
        
        # 6. Feature Importance (If Random Forest is used)
        if "Random Forest" in model_name:
            st.write("**Feature Importance (Random Forest)**")
            importances = model.feature_importances_
            features = df.drop('Outcome', axis=1).columns
            fig6, ax6 = plt.subplots(figsize=(8, 4))
            sns.barplot(x=importances, y=features, palette='mako', ax=ax6)
            st.pyplot(fig6)

# ================= TAB 3: HISTORY =================
with tab3:
    st.subheader("Recent Predictions")
    history_file = 'prediction_history.csv'
    if os.path.exists(history_file):
        history_df = pd.read_csv(history_file)
        st.dataframe(history_df.tail(10)) # Show last 10 predictions
        
        with open(history_file, "rb") as file:
            st.download_button(label="Download History CSV", data=file, file_name="prediction_history.csv", mime="text/csv")
    else:
        st.write("No predictions made yet. Go to the Prediction tab to test the model!")