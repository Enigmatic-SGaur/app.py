import streamlit as st
import numpy as np
import joblib

# Set up the page appearance
st.set_page_config(
    page_title="Bengaluru Valuation EnSgine", 
    page_icon="🏢", 
    layout="centered"
)

# 1. Load the trained assets downloaded from Colab
@st.cache_resource # Keeps the model loaded in memory so it runs instantly
def load_assets():
    try:
        # If your Colab script saved it as 'trained_model.sav', update the filename here
        model = joblib.load('real_estate_model.pkl')
        model_features = joblib.load('model_features.pkl')
        return model, model_features
    except FileNotFoundError:
        return None, None

model, model_features = load_assets()

# Error handling if files are missing from the folder
if model is None or model_features is None:
    st.error("❌ Error: Missing Model Artifacts!")
    st.markdown("""
    Please ensure the following files are copied into this exact folder:
    * `real_estate_model.pkl` (or your trained model file)
    * `model_features.pkl`
    """)
    st.stop()

# 2. Build the User Interface UI
st.title("🏢 Bengaluru House Price Prediction Platform")
st.write("Input real estate property structural metrics to estimate market pricing valuations.")
st.write("---")

# Input fields for numerical features
total_sqft = st.number_input("Total Area (Square Feet)", min_value=300, max_value=15000, value=1200, step=50)
bath = st.slider("Number of Bathrooms", min_value=1, max_value=8, value=2)
balcony = st.slider("Number of Balconies", min_value=0, max_value=4, value=1)

# Extract neighborhood locations from the one-hot encoded features
# First 3 columns are total_sqft, bath, and balcony. The rest are locations.
all_locations = sorted(model_features[3:]) 
location = st.selectbox("Select Neighborhood Location", options=["Select a location"] + all_locations)

st.write("---")

# 3. Execution Phase (When user clicks the button)
if st.button("Calculate Market Valuation", type="primary"):
    if location == "Select a location":
        st.warning("Please choose a valid neighborhood location to calculate values.")
    else:
        # Create an empty input array filled with zeros matching the size the model expects
        input_vector = np.zeros(len(model_features))
        
        # Assign the numerical values to the first 3 positions
        input_vector[0] = total_sqft
        input_vector[1] = bath
        input_vector[2] = balcony
        
        # Find the index of the selected location and flip its value to 1 (One-Hot Encoding)
        if location in model_features:
            loc_index = model_features.index(location)
            input_vector[loc_index] = 1
            
        # Make the real-time prediction
        predicted_price = model.predict([input_vector])[0]
        
        # Display the result beautifully
        st.balloons()
        st.success(f"### 🎉 Estimated Property Valuation: ₹ {predicted_price:.2f} Lakhs")
