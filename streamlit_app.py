# === streamlit_app.py ===
import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image

# Load model, scaler, accuracy, and report
model = joblib.load('cancer_prediction_model.pkl')
scaler = joblib.load('scaler.pkl')
accuracy = joblib.load('model_accuracy.pkl')
report = joblib.load('model_report.pkl')

st.title("🧬 Breast Cancer Prediction App")
st.caption("Model Version: v1.0 | Trained on: 2025-06-09")
st.caption("🔢 Model trained on 2000 synthetic samples (via SMOTE)")
st.caption("📂 Data Source: External dataset (breast-cancer.csv) with 2000 samples using SMOTE")
st.markdown("⚠️ **Disclaimer:** This tool is for educational purposes only. Not for medical use.")

features = [
    "radius_mean", "texture_mean", "perimeter_mean", "area_mean", "smoothness_mean",
    "compactness_mean", "concavity_mean", "concave points_mean", "symmetry_mean",
    "fractal_dimension_mean"
]

# Display input form
st.header("🔍 Enter Tumor Features")
user_inputs = []
example_case = st.selectbox("Use an example case?", ("No", "Benign Sample", "Malignant Sample"))

preset_data = {
    "Benign Sample": [12.0, 14.0, 78.0, 450.0, 0.08, 0.05, 0.03, 0.02, 0.15, 0.06],
    "Malignant Sample": [20.0, 22.0, 130.0, 1300.0, 0.15, 0.25, 0.2, 0.15, 0.3, 0.1]
}

for i, feature in enumerate(features):
    if example_case != "No":
        default_val = preset_data[example_case][i]
    else:
        default_val = 0.0
    value = st.slider(f"{feature}", 0.0, 2000.0, default_val, 0.01)
    user_inputs.append(value)

# Predict on user input
if st.button("Predict"):
    input_np = np.array(user_inputs).reshape(1, -1)
    input_scaled = scaler.transform(input_np)
    prediction = model.predict(input_scaled)

    st.subheader("🧠 Prediction Result")
    if prediction[0] == 1:
        st.success("🟢 The tumor is **Benign**.")
        st.image("benign.jpg", caption="Benign Tumor", use_container_width=True)
    else:
        st.error("🔴 The tumor is **Malignant**.")
        st.image("malignant.jpg", caption="Malignant Tumor", use_container_width=True)

    st.info(f"**Model Accuracy:** {accuracy * 100:.2f}%")

    st.subheader("📊 Input Feature - Bar Chart")
    fig_bar, ax_bar = plt.subplots()
    ax_bar.barh(features, user_inputs, color='skyblue')
    ax_bar.set_xlabel("Value")
    ax_bar.set_title("Tumor Feature Values")
    st.pyplot(fig_bar)

    st.subheader("🧾 Radar Chart - Tumor Profile")
    angles = np.linspace(0, 2 * np.pi, len(features), endpoint=False).tolist()
    values = user_inputs + [user_inputs[0]]
    angles += [angles[0]]
    fig_radar, ax_radar = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    ax_radar.plot(angles, values, color='red', linewidth=2)
    ax_radar.fill(angles, values, color='red', alpha=0.25)
    ax_radar.set_thetagrids(np.degrees(angles[:-1]), features)
    ax_radar.set_title("Tumor Feature Profile", fontsize=14)
    st.pyplot(fig_radar)

# Metrics panel
st.header("📈 Model Performance")
st.write("### Classification Report")
st.json(report)

# Optional: Upload CSV for bulk prediction
st.header("📤 Bulk Prediction")
uploaded_file = st.file_uploader("Upload CSV with feature columns for multiple patients")
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    if set(features).issubset(df.columns):
        input_scaled = scaler.transform(df[features])
        predictions = model.predict(input_scaled)
        df['Prediction'] = ['Benign' if p == 1 else 'Malignant' for p in predictions]
        st.write(df)
        st.download_button("Download Predictions", df.to_csv(index=False), "predictions.csv")
    else:
        st.error("Uploaded file does not contain the required feature columns.")
