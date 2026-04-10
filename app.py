import streamlit as st
import pickle
import pandas as pd
import requests
from streamlit_lottie import st_lottie

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Diabetes Risk Predictor",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- HELPER FUNCTIONS ---
def load_lottieurl(url: str):
    """Loads a Lottie animation from a URL."""
    r = requests.get(url)
    if r.status_code != 200:
        return None
    return r.json()

@st.cache_resource
def load_model():
    """Loads the scikit-learn KNN model."""
    with open('model.pkl', 'rb') as file:
        model = pickle.load(file)
    return model

# --- LOAD ASSETS ---
# Medical animation from LottieFiles
lottie_medical = load_lottieurl("https://assets9.lottiefiles.com/packages/lf20_5njp3vgg.json")
model = load_model()

# --- HEADER SECTION ---
col1, col2 = st.columns([1, 3])
with col1:
    if lottie_medical:
        st_lottie(lottie_medical, height=150, key="medical_anim")
with col2:
    st.title("🩺 Diabetes Risk Predictor AI")
    st.markdown("Enter the patient's vitals below to predict the likelihood of diabetes using our K-Nearest Neighbors model.")

st.divider()

# --- INPUT SECTION ---
st.header("Patient Information")

# Create 3 columns for a clean, organized input interface
col_a, col_b, col_c = st.columns(3)

with col_a:
    pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=0, step=1)
    skin_thickness = st.number_input("Skin Thickness (mm)", min_value=0, max_value=100, value=20, step=1)
    pedigree = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5, step=0.01)

with col_b:
    glucose = st.number_input("Glucose Level", min_value=0, max_value=300, value=120, step=1)
    insulin = st.number_input("Insulin Level (IU/mL)", min_value=0, max_value=900, value=80, step=1)
    age = st.number_input("Age (Years)", min_value=1, max_value=120, value=30, step=1)

with col_c:
    blood_pressure = st.number_input("Blood Pressure (mm Hg)", min_value=0, max_value=200, value=70, step=1)
    bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0, step=0.1)

st.markdown("<br>", unsafe_allow_html=True)

# --- PREDICTION SECTION ---
# Center the button
_, center_col, _ = st.columns([1, 1, 1])

with center_col:
    predict_clicked = st.button("🔮 Analyze Vitals", use_container_width=True)

if predict_clicked:
    # Match the exact feature names from the trained model
    input_df = pd.DataFrame([{
        'Pregnancies': pregnancies,
        'Glucose': glucose,
        'BloodPressure': blood_pressure,
        'SkinThickness': skin_thickness,
        'Insulin': insulin,
        'BMI': bmi,
        'DiabetesPedigreeFunction': pedigree,
        'Age': age
    }])
    
    with st.spinner("Running AI analysis..."):
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0]
        
    st.divider()
    st.subheader("Diagnostic Assessment")
    
    # Display animated results based on the prediction
    if prediction == 1:
        st.error("### ⚠️ High Risk Detected")
        st.write(f"The model indicates a **{probability[1]*100:.1f}%** probability of testing positive for diabetes.")
        st.info("Recommendation: Please consult a healthcare professional for clinical testing and advice.")
    else:
        st.success("### 🌟 Low Risk Detected")
        st.write(f"The model indicates a **{probability[0]*100:.1f}%** probability of testing negative for diabetes.")
        st.balloons() # Triggers Streamlit's native balloon animation
