
Vehicle Pricing & Buyer Probability Demo
----------------------------------------
Files produced:
- data/vehicle_combined_synthetic.csv  (synthetic dataset)
- models/preprocessor_price.joblib
- models/xgb_price.joblib
- models/preprocessor_buy.joblib
- models/xgb_buy.joblib
- app/streamlit_app.py (Streamlit dashboard)

How to run locally:
1) Create a virtual environment and install dependencies:
   pip install -r requirements.txt
2) Run: streamlit run app/streamlit_app.py
3) Open the local URL shown by Streamlit (usually http://localhost:8501)

Note: Models were trained on synthetic data. Replace dataset with your real CSV and retrain for production.
