import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("rainfall.csv")

# Create target column
data['RainTomorrow'] = data['Rainfall (mm)'].apply(lambda x: 1 if x > 0 else 0)

# Select features
features = [
    'Temperature_Avg (°C)',
    'Humidity (%)',
    'Wind_Speed (km/h)',
    'Pressure (hPa)',
    'Cloud_Cover (%)'
]

X = data[features]
y = data['RainTomorrow']

# Handle missing values
imputer = SimpleImputer(strategy='mean')
X = imputer.fit_transform(X)

# Scaling
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
print("Model Accuracy:", accuracy_score(y_test, y_pred))

# Save model files
pickle.dump(model, open("rainfall.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))
pickle.dump(imputer, open("imputer.pkl", "wb"))

print("Model saved successfully!")
