# app/streamlit_app.py  (overwrite)
import streamlit as st
import joblib
import pandas as pd
import numpy as np
st.set_page_config(page_title="Vehicle Pricing & Buyer Probability", layout="centered")

# load preprocessors & models (these should exist after training)
try:
    pre_price = joblib.load("models/preprocessor_price.joblib")
    model_price = joblib.load("models/xgb_price.joblib")
    pre_buyprice = joblib.load("models/preprocessor_buyprice.joblib")
    model_buyprice = joblib.load("models/xgb_buyprice.joblib")
    pre_buy = joblib.load("models/preprocessor_buy.joblib")
    model_buy = joblib.load("models/xgb_buy.joblib")
except Exception as e:
    st.error(f"Model load failed: {e}\nMake sure you ran train_models_buying.py and models/ files exist.")
    st.stop()

st.title("Vehicle Price (Selling) & Dealer Buying Price + Buyer Probability")
st.markdown("Enter vehicle + lead details. App returns: Customer selling price, Dealer buying price, Buy-probability, and advice.")

with st.form("input_form"):
    col1, col2 = st.columns(2)
    with col1:
        brand = st.selectbox("Brand", options=["MARUTI","HYUNDAI","HONDA","TOYOTA","TATA","KIA","FORD","BMW","AUDI"])
        model = st.selectbox("Model", options=["MODEL_A","MODEL_B","MODEL_C","MODEL_D","MODEL_E"])
        year = st.number_input("Year", min_value=2008, max_value=2025, value=2018, step=1)
        age = 2025 - year
        km_driven = st.number_input("KM driven", min_value=0, max_value=1000000, value=50000, step=1000)
        fuel = st.selectbox("Fuel", options=["Petrol","Diesel","CNG","Hybrid"])
        transmission = st.selectbox("Transmission", options=["Manual","Automatic"])
        owners = st.selectbox("Owners", options=[1,2,3])
        condition_score = st.slider("Condition score (0-100)", 0, 100, 75)
        service_history = st.selectbox("Service history (1=yes, 0=no)", options=[1,0])
        accident_history = st.selectbox("Accident history (1=yes, 0=no)", options=[0,1])
        listing_city = st.selectbox("City", options=["Pune","Mumbai","Nashik","Bengaluru","Hyderabad","Chennai"])
        owner_type = st.selectbox("Owner type", options=["Individual","Dealer"])
    with col2:
        # buying-price specific fields
        dealer_margin = st.slider("Dealer target margin (0.05 = 5%)", 0.05, 0.25, 0.12, step=0.01)
        seller_urgency = st.selectbox("Seller urgency (0 low,1 med,2 high)", options=[0,1,2])
        negotiation_level = st.selectbox("Negotiation level (1-5, 1 low negotiation)", options=[1,2,3,4,5])
        # buyer fields
        customer_budget = st.number_input("Customer Budget (₹)", min_value=0, max_value=100000000, value=500000, step=1000)
        customer_income = st.number_input("Customer Income (monthly ₹)", min_value=0, max_value=10000000, value=40000, step=1000)
        test_drive = st.selectbox("Test drive taken?", options=[1,0])
        followups = st.number_input("Number of follow-ups", min_value=0, max_value=50, value=1, step=1)
        customer_age = st.number_input("Customer age", min_value=18, max_value=90, value=30, step=1)
    submitted = st.form_submit_button("Predict")

if submitted:
    # Prepare inputs for models
    price_input = {"brand":brand,"model":model,"year":year,"age":age,"km_driven":km_driven,"fuel":fuel,"transmission":transmission,"owners":owners,"condition_score":condition_score,"service_history":service_history,"accident_history":accident_history,"listing_city":listing_city,"owner_type":owner_type}
    buyprice_input = price_input.copy()
    buyprice_input.update({"dealer_margin": dealer_margin, "negotiation_level": negotiation_level, "seller_urgency": seller_urgency})
    buyprob_input = {"brand":brand,"model":model,"age":age,"km_driven":km_driven,"fuel":fuel,"transmission":transmission,"owners":owners,"condition_score":condition_score,"listing_city":listing_city,"owner_type":owner_type,"customer_budget":customer_budget,"customer_income":customer_income,"test_drive":test_drive,"followups":followups,"negotiation_level":negotiation_level,"customer_age":customer_age}

    # Predict selling price
    try:
        selling_price = float(model_price.predict(pre_price.transform(pd.DataFrame([price_input])))[0])
    except Exception as e:
        st.error(f"Failed to predict selling price: {e}")
        st.stop()

    # Predict buying price (dealer)
    try:
        buyprice_val = float(model_buyprice.predict(pre_buyprice.transform(pd.DataFrame([buyprice_input])))[0])
    except Exception as e:
        st.error(f"Failed to predict buying price: {e}")
        st.stop()

    # Predict buy probability
    try:
        prob = float(model_buy.predict_proba(pre_buy.transform(pd.DataFrame([buyprob_input])))[0,1])
    except Exception as e:
        st.error(f"Failed to predict buy probability: {e}")
        st.stop()

    # Show results
    st.success(f"Predicted customer selling price: ₹ {int(selling_price):,}")
    st.success(f"Predicted dealer buying price: ₹ {int(buyprice_val):,}")
    st.info(f"Predicted customer buy probability: {round(prob*100,2)}%")

    # Advice logic
    margin_gap = selling_price - buyprice_val
    margin_pct = margin_gap / selling_price
    if prob > 0.7 and margin_pct >= 0.08:
        st.write("Advice: Strong BUY — high intent & good margin.")
    elif prob > 0.5 and margin_pct >= 0.05:
        st.write("Advice: Consider buying — moderate intent & acceptable margin.")
    else:
        st.write("Advice: Low priority — either low intent or low margin. Negotiate or skip.")
