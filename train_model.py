import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE
import joblib

# Load external dataset
df = pd.read_csv("breast-cancer.csv")

# Clean and prepare data
df = df.drop(columns=['id'])  # Drop ID column
df['diagnosis'] = df['diagnosis'].map({'M': 0, 'B': 1})  # Map M/B to 0/1

# Select relevant features
selected_features = [
    "radius_mean", "texture_mean", "perimeter_mean", "area_mean", "smoothness_mean",
    "compactness_mean", "concavity_mean", "concave points_mean", "symmetry_mean",
    "fractal_dimension_mean"
]

X = df[selected_features]
y = df['diagnosis']

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply SMOTE to generate synthetic samples
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_scaled, y)

# Limit to 2000 samples for consistency
X_resampled = X_resampled[:2000]
y_resampled = y_resampled[:2000]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred, output_dict=True)

# Save artifacts
joblib.dump(model, 'cancer_prediction_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(accuracy, 'model_accuracy.pkl')
joblib.dump(report, 'model_report.pkl')

print(f"Model trained successfully. Accuracy: {accuracy * 100:.2f}%")
