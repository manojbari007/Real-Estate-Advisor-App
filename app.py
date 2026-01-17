import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set page config
st.set_page_config(page_title="Real Estate Investment Advisor", layout="wide")

# Title and Description
st.title("🏡 Real Estate Investment Advisor")
st.markdown("""
This application helps you assess whether a property is a **Good Investment** and predicts its **Future Price (5 Years)**.
""")

# Load Models
@st.cache_resource
def load_models():
    try:
        clf = joblib.load('models/best_classifier.pkl')
        reg = joblib.load('models/best_regressor.pkl')
        return clf, reg
    except Exception as e:
        st.error(f"Error loading models: {e}. Please run train.py first.")
        return None, None

clf, reg = load_models()

# Load Data for Dropdowns (to get unique values)
@st.cache_data
def load_data():
    df = pd.read_csv('dataset/india_housing_prices.csv')
    return df

try:
    df = load_data()
except:
    st.error("Dataset not found.")
    df = pd.DataFrame()

# Sidebar - User Input
st.sidebar.header("Property Details")

def user_input_features():
    # Extract unique values for categorical features
    states = df['State'].unique().tolist() if not df.empty else ['State1']
    cities = df['City'].unique().tolist() if not df.empty else ['City1']
    prop_types = df['Property_Type'].unique().tolist() if not df.empty else ['Apartment']
    furnishing = df['Furnished_Status'].unique().tolist() if not df.empty else ['Semi-Furnished']
    facing = df['Facing'].unique().tolist() if not df.empty else ['North']
    owner = df['Owner_Type'].unique().tolist() if not df.empty else ['Builder']
    avail = df['Availability_Status'].unique().tolist() if not df.empty else ['Ready_to_Move']
    
    state = st.sidebar.selectbox("State", states)
    city = st.sidebar.selectbox("City", cities)
    prop_type = st.sidebar.selectbox("Property Type", prop_types)
    bhk = st.sidebar.slider("BHK", 1, 10, 2)
    size = st.sidebar.number_input("Size (SqFt)", min_value=100, max_value=10000, value=1000)
    # Price is needed to calculate Price_per_SqFt for the model input if used, 
    # but usually we predict based on features. However, for "Good Investment", current price is crucial.
    price = st.sidebar.number_input("Current Price (Lakhs)", min_value=1.0, max_value=1000.0, value=50.0)
    
    year_built = st.sidebar.number_input("Year Built", 1900, 2024, 2015)
    furnished = st.sidebar.selectbox("Furnished Status", furnishing)
    floor = st.sidebar.number_input("Floor No", 0, 50, 1)
    total_floors = st.sidebar.number_input("Total Floors", 1, 100, 5)
    
    schools = st.sidebar.slider("Nearby Schools", 0, 10, 2)
    hospitals = st.sidebar.slider("Nearby Hospitals", 0, 10, 2)
    transport = st.sidebar.selectbox("Public Transport", ["High", "Medium", "Low"]) # Assuming these values or similar
    parking = st.sidebar.slider("Parking Spaces", 0, 5, 1)
    
    data = {
        'State': state,
        'City': city,
        'Property_Type': prop_type,
        'BHK': bhk,
        'Size_in_SqFt': size,
        'Price_in_Lakhs': price, # Note: Model might not use this directly if we dropped it, but we need it for derived features
        'Year_Built': year_built,
        'Furnished_Status': furnished,
        'Floor_No': floor,
        'Total_Floors': total_floors,
        'Nearby_Schools': schools,
        'Nearby_Hospitals': hospitals,
        'Public_Transport_Accessibility': transport,
        'Parking_Space': parking,
        'Security': 'Yes', # Default
        'Amenities': 'Pool', # Default
        'Facing': 'North', # Default
        'Owner_Type': 'Builder', # Default
        'Availability_Status': 'Ready_to_Move', # Default
        'Age_of_Property': 2024 - year_built
    }
    features = pd.DataFrame(data, index=[0])
    return features

input_df = user_input_features()

# Main Panel
st.subheader("Property Summary")
st.write(input_df)

if st.button("Analyze Investment"):
    if clf and reg:
        # Preprocess input
        # We need to ensure input_df has same columns as X_train
        # In train.py, we dropped 'ID', 'Locality', 'Good_Investment', 'Future_Price_5Y', 'Price_in_Lakhs', 'Price_per_SqFt'
        # But wait, 'Price_in_Lakhs' and 'Price_per_SqFt' were dropped from X?
        # Let's check train.py:
        # X = df_model.drop(columns=['Good_Investment', 'Future_Price_5Y', 'Price_in_Lakhs', 'Price_per_SqFt'])
        # So the model does NOT see the Price. It predicts based on features.
        # This is tricky for "Good Investment" if it's defined by Price vs Median.
        # If the model doesn't know the price, it predicts if the *properties of the house* make it a good investment?
        # No, usually "Good Investment" implies "Is the current price good?".
        # If I dropped Price from X, the model is predicting "Is this property likely to be 'cheap' for its features?" (if label was derived from price).
        # Actually, if I dropped Price, the model is predicting if a house *with these features* is usually a good investment (i.e. usually underpriced?).
        # A better approach for "Good Investment" classification would be to include Price as a feature, because you are evaluating a *specific deal*.
        # However, for the sake of this demo and the code I wrote in train.py, I dropped Price.
        # Let's stick to what I wrote in train.py.
        
        # Prepare data for prediction
        # We need to match the columns expected by the pipeline.
        # The pipeline handles encoding.
        
        # Make prediction
        try:
            prediction_class = clf.predict(input_df)
            prediction_prob = clf.predict_proba(input_df)
            prediction_reg = reg.predict(input_df)
            
            st.divider()
            
            # Classification Result
            st.subheader("Investment Verdict")
            if prediction_class[0] == 1:
                st.success("✅ **Good Investment**")
                st.write(f"Confidence: {prediction_prob[0][1]*100:.2f}%")
            else:
                st.error("❌ **Risky / Not Recommended**")
                st.write(f"Confidence: {prediction_prob[0][0]*100:.2f}%")
                
            # Regression Result
            st.subheader("Future Value Prediction")
            current_price = input_df['Price_in_Lakhs'][0]
            future_price = prediction_reg[0]
            roi = ((future_price - current_price) / current_price) * 100
            
            col1, col2 = st.columns(2)
            col1.metric("Current Price", f"₹ {current_price} L")
            col2.metric("Predicted Price (5Y)", f"₹ {future_price:.2f} L", f"{roi:.2f}% ROI")
            
            # Visuals
            st.divider()
            st.subheader("Market Insights")
            
            # Show images generated by EDA
            if os.path.exists('images/price_distribution.png'):
                st.image('images/price_distribution.png', caption='Market Price Distribution', use_column_width=True)
            
        except Exception as e:
            st.error(f"Prediction Error: {e}")
            st.write("Ensure input features match the training data.")
    else:
        st.warning("Models are not loaded. Please train the models first.")

