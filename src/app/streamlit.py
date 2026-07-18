import streamlit as st
import requests
import pandas as pd
import json

st.set_page_config(page_title="ChurnOps Dashboard", layout="wide")
API_URL = "http://localhost:8000"

st.title("ChurnOps Dashboard")
st.markdown("End-to-end MLOps pipeline predicting churn, live ROI optimization, and AI-driven segmentation.")

tab1, tab2, tab3 = st.tabs(["Single Predictor", "Batch Upload", "Business ROI Calculator"])

with tab1:
    st.header("Predict Single Customer")
    
    col1, col2 = st.columns(2)
    with col1:
        tenure = st.number_input("Tenure (Months)", min_value=0, value=4)
        complain = st.selectbox("Complain in last month?", [0, 1], index=1)
        cashback = st.number_input("Cashback Amount", min_value=0.0, value=140.0)
        city_tier = st.selectbox("City Tier", [1, 2, 3])
    with col2:
        last_order = st.number_input("Days Since Last Order", min_value=0, value=10)
        sat_score = st.slider("Satisfaction Score", 1, 5, 3)
        order_count = st.number_input("Order Count", min_value=1, value=2)
        
    if st.button("Predict Risk"):
        payload = {
            "Tenure": tenure,
            "Complain": complain,
            "CashbackAmount": cashback,
            "CityTier": city_tier,
            "DaySinceLastOrder": last_order,
            "SatisfactionScore": sat_score,
            "OrderCount": order_count
        }
        
        try:
            res = requests.post(f"{API_URL}/predict", json=payload)
            if res.status_code == 200:
                data = res.json()
                st.metric(label="Churn Probability", value=f"{data['churn_probability']:.2%}")
                st.write(f"**Risk Tier:** {data['risk_tier']}")
                st.write(f"**Segment:** {data['assigned_segment']}")
                
                st.subheader("Top Contributing Factors")
                st.json(data['contributing_factors'])
            else:
                st.error(f"Error: {res.text}")
        except Exception as e:
            st.error(f"API Connection Error: {e}. Is the FastAPI server running?")

with tab2:
    st.header("Batch Upload")
    uploaded_file = st.file_uploader("Upload CSV of Customers", type=['csv'])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write(f"Loaded {len(df)} records.")
        
        if st.button("Score Batch"):
            results = []
            progress_bar = st.progress(0)
            for i, row in df.iterrows():
                try:
                    payload = row.to_dict()
                    # Convert pandas NaNs to None for JSON
                    payload = {k: (None if pd.isna(v) else v) for k, v in payload.items()}
                    res = requests.post(f"{API_URL}/predict", json=payload)
                    if res.status_code == 200:
                        data = res.json()
                        results.append({
                            "Churn_Probability": data['churn_probability'],
                            "Segment": data['assigned_segment']
                        })
                    else:
                        results.append({"Churn_Probability": None, "Segment": "Error"})
                except:
                    results.append({"Churn_Probability": None, "Segment": "API Error"})
                progress_bar.progress((i + 1) / len(df))
            
            res_df = pd.DataFrame(results)
            final_df = pd.concat([df.reset_index(drop=True), res_df], axis=1)
            final_df = final_df.sort_values(by="Churn_Probability", ascending=False)
            
            st.dataframe(final_df.head(20))
            st.download_button(
                "Download Scored Data",
                final_df.to_csv(index=False),
                "scored_customers.csv",
                "text/csv"
            )

with tab3:
    st.header("Business ROI Calculator")
    st.markdown("Adjust the parameters to see the estimated Net Monetary Gain of intervening on high-risk customers.")
    
    clv = st.slider("Average Customer LTV ($)", min_value=100, max_value=1000, value=500, step=50)
    offer_cost = st.slider("Cost of Retention Offer ($)", min_value=0, max_value=50, value=10, step=1)
    
    # In a real app, this would dynamically fetch from the model's metrics or re-calculate CM.
    # For now, we simulate based on an assumed True Positive and False Positive rate for demo purposes.
    st.write("Assuming a test set of 1000 users with a 15% baseline churn rate:")
    tp = 150 * 0.91 # 91% recall
    fp = 850 * 0.20 # 20% FPR
    
    net_profit = (tp * clv) - (fp * offer_cost)
    st.metric(label="Estimated Net Monthly Profit via Model Intervention", value=f"${net_profit:,.2f}")
    
    if net_profit > 0:
        st.success("This model is currently driving positive ROI.")
    else:
        st.error("Threshold adjustment required. ROI is negative.")
