import pandas as pd
import numpy as np
import urllib.request
import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

print("--- Diabetes Risk Prediction System ---")

# 1. Download Dataset if it doesn't exist
dataset_path = 'diabetes.csv'
if not os.path.exists(dataset_path):
    print("Downloading Pima Indians Diabetes Dataset...")
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
    urllib.request.urlretrieve(url, dataset_path)
    # Add headers and save
    df_raw = pd.read_csv(dataset_path, header=None, names=columns)
    df_raw.to_csv(dataset_path, index=False)

# 2. Load Dataset
print("\nLoading dataset...")
df = pd.read_csv(dataset_path)
print("First 5 rows:")
print(df.head())
print("\nDataset Info:")
print(df.info())

# 3. Data Preprocessing
print("\nPreprocessing data...")
# Replace 0 values with the mean for specific columns (0 is invalid for these health metrics)
cols_to_clean = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in cols_to_clean:
    df[col] = df[col].replace(0, df[col].mean())

# Split features and target
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# Train-test split (80:20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Machine Learning Models
models = {
    "Logistic Regression": LogisticRegression(),
    "Decision Tree Classifier": DecisionTreeClassifier(random_state=42),
    "Random Forest Classifier": RandomForestClassifier(n_estimators=100, random_state=42)
}

best_accuracy = 0
best_model = None
best_model_name = ""
best_predictions = None

print("\nTraining and comparing models...")
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    
    print(f"{name} Accuracy: {acc * 100:.2f}%")
    
    if acc > best_accuracy:
        best_accuracy = acc
        best_model = model
        best_model_name = name
        best_predictions = y_pred

# 5. Model Evaluation (Best Model)
print(f"\n--- Best Model Selected: {best_model_name} ---")
print(f"Accuracy: {accuracy_score(y_test, best_predictions):.4f}")
print(f"Precision: {precision_score(y_test, best_predictions):.4f}")
print(f"Recall: {recall_score(y_test, best_predictions):.4f}")
print(f"F1 Score: {f1_score(y_test, best_predictions):.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, best_predictions))

print("\nClassification Report:")
print(classification_report(y_test, best_predictions))

# Save the best model and scaler
with open('model.pkl', 'wb') as f:
    pickle.dump({'model': best_model, 'name': best_model_name}, f)

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("\nSuccess: model.pkl and scaler.pkl saved to disk!")