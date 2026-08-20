import streamlit as st
import pandas as pd
import pickle

# Load model and scaler
with open('model.pkl', 'rb') as file:
    data = pickle.load(file)

model = data['model']
scaler = data['scaler']

# Page Configuration
st.set_page_config(
    page_title="SVM Classification",
    page_icon="🩺",
    layout="centered"
)

# CSS
st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #061826, #0b2638, #0f3449);
    color: white;
}

.main {
    padding-top: 2rem;
}

.title-box {
    background: linear-gradient(135deg, #0d47a1, #1565c0);
    padding: 30px;
    border-radius: 20px;
    text-align: center;
    color: white;
    margin-bottom: 30px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.35);
}

.title-box h1 {
    margin: 0;
    font-size: 35px;
    font-weight: 700;
}

.title-box p {
    margin-top: 10px;
    font-size: 17px;
    color: #d9efff;
}

.section-title {
    color: #64d8ff;
    font-size: 22px;
    font-weight: bold;
    margin-top: 20px;
    margin-bottom: 12px;
}

div[data-testid="stNumberInput"] label {
    color: #d9efff !important;
    font-weight: 600;
}

div[data-testid="stNumberInput"] input {
    background-color: #102f42 !important;
    color: white !important;
    border: 1px solid #28627f !important;
    border-radius: 10px !important;
}

div[data-testid="stNumberInput"] input:focus {
    border: 1px solid #64d8ff !important;
    box-shadow: 0 0 8px rgba(100,216,255,0.3) !important;
}

div.stButton > button {
    width: 100%;
    height: 52px;
    border-radius: 12px;
    background: linear-gradient(135deg, #00acc1, #1565c0);
    color: white;
    font-size: 18px;
    font-weight: bold;
    border: none;
    box-shadow: 0 6px 20px rgba(0,172,193,0.3);
}

div.stButton > button:hover {
    background: linear-gradient(135deg, #26c6da, #1976d2);
    color: white;
    transform: scale(1.01);
}

div[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
}

</style>
""", unsafe_allow_html=True)

# Title
st.markdown("""
<div class="title-box">
    <h1>🩺 Breast Cancer Classification</h1>
    <p>Machine Learning Prediction using Support Vector Machine (SVM)</p>
</div>
""", unsafe_allow_html=True)

# Section
st.markdown(
    "<div class='section-title'>📊 Enter Tumor Measurements</div>",
    unsafe_allow_html=True
)

# Input fields
radius = st.number_input(
    label="Mean Radius",
    min_value=0.0,
    value=14.0
)

texture = st.number_input(
    label="Mean Texture",
    min_value=0.0,
    value=20.0
)

perimeter = st.number_input(
    label="Mean Perimeter",
    min_value=0.0,
    value=90.0
)

area = st.number_input(
    label="Mean Area",
    min_value=0.0,
    value=600.0
)

smoothness = st.number_input(
    label="Mean Smoothness",
    min_value=0.0,
    value=0.1
)

# Other values
compactness = 0.1
concavity = 0.1
concave_points = 0.05
symmetry = 0.2
fractal_dimension = 0.06

radius_error = 0.5
texture_error = 1.0
perimeter_error = 3.0
area_error = 40.0
smoothness_error = 0.007

compactness_error = 0.02
concavity_error = 0.03
concave_points_error = 0.01
symmetry_error = 0.02
fractal_dimension_error = 0.003

worst_radius = 16.0
worst_texture = 25.0
worst_perimeter = 105.0
worst_area = 800.0
worst_smoothness = 0.12
worst_compactness = 0.2
worst_concavity = 0.2
worst_concave_points = 0.1
worst_symmetry = 0.3
worst_fractal_dimension = 0.08

st.markdown("<br>", unsafe_allow_html=True)

# Prediction Button
if st.button("🔍 Predict Tumor Class"):

    # Create input
    input_data = pd.DataFrame({
        'mean radius': [radius],
        'mean texture': [texture],
        'mean perimeter': [perimeter],
        'mean area': [area],
        'mean smoothness': [smoothness],
        'mean compactness': [compactness],
        'mean concavity': [concavity],
        'mean concave points': [concave_points],
        'mean symmetry': [symmetry],
        'mean fractal dimension': [fractal_dimension],
        'radius error': [radius_error],
        'texture error': [texture_error],
        'perimeter error': [perimeter_error],
        'area error': [area_error],
        'smoothness error': [smoothness_error],
        'compactness error': [compactness_error],
        'concavity error': [concavity_error],
        'concave points error': [concave_points_error],
        'symmetry error': [symmetry_error],
        'fractal dimension error': [fractal_dimension_error],
        'worst radius': [worst_radius],
        'worst texture': [worst_texture],
        'worst perimeter': [worst_perimeter],
        'worst area': [worst_area],
        'worst smoothness': [worst_smoothness],
        'worst compactness': [worst_compactness],
        'worst concavity': [worst_concavity],
        'worst concave points': [worst_concave_points],
        'worst symmetry': [worst_symmetry],
        'worst fractal dimension': [worst_fractal_dimension]
    })

    # Scale input data
    input_scaled = scaler.transform(input_data)

    # Make prediction
    prediction = model.predict(input_scaled)

    # Display result
    result = prediction[0]

    st.markdown(
        "<div class='section-title'>🎯 Prediction Result</div>",
        unsafe_allow_html=True
    )

    if result == 0:
        st.error("⚠️ Malignant Tumor")
    else:
        st.success("✅ Benign Tumor")

    st.markdown(
        "<div class='section-title'>📋 Input Values</div>",
        unsafe_allow_html=True
    )

    st.dataframe(
        input_data,
        use_container_width=True
    )