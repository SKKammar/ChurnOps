import streamlit as st
import requests
import pandas as pd
import json

st.set_page_config(page_title="ChurnOps Dashboard", layout="wide")
API_URL = "http://127.0.0.1:8000"

import streamlit as st
import requests
import pandas as pd

st.set_page_config(page_title="ChurnOps Enterprise", layout="wide")
API_URL = "http://localhost:8000"

st.title("ChurnOps: Enterprise Retention Engine")

tab_guide, tab_single, tab_batch, tab_roi = st.tabs([
    "Executive Guide", 
    "Predict Single Customer", 
    "Batch Processing", 
    "Business ROI Simulator"
])

with tab_guide:
    st.header("Executive Summary & Operational Guide")
    
    st.markdown("### 1. Business Objective")
    st.write("Customer acquisition in the Indian e-commerce sector is increasingly expensive. Blindly distributing discounts to all users degrades profit margins, while taking no action leads to the loss of high-value shoppers. This application provides a targeted, data-driven approach to customer retention.")
    
    st.markdown("### 2. Core Capabilities")
    st.write("- **Risk Prediction:** Utilizes an XGBoost machine learning model trained on historical behavioral data to calculate the exact probability of customer churn.")
    st.write("- **AI Explainability:** Employs SHAP (SHapley Additive exPlanations) to isolate the specific features driving a customer's risk score, enabling targeted interventions.")
    st.write("- **Automated Segmentation:** Uses K-Means clustering to categorize at-risk users into distinct cohorts (e.g., High-Value Loyalists vs. Discount Seekers).")
    st.write("- **ROI Optimization:** Calculates the expected financial impact (in INR) of retention campaigns by weighing Customer Lifetime Value (CLV) against intervention costs.")

    st.markdown("### 3. Usage Instructions")
    st.write("- Navigate to **Predict Single Customer** to analyze real-time data for an individual user.")
    st.write("- Navigate to **Batch Processing** to upload a CSV of today's active users and score them in bulk. A demo template is available there.")
    st.write("- Navigate to **Business ROI Simulator** to dynamically project the financial outcomes of your retention strategy.")

    st.markdown("### 4. Operational Security & Privacy")
    st.write("This system runs entirely on internal infrastructure. No customer personally identifiable information (PII) is required for inference—only anonymized behavioral metrics (e.g., tenure, order count). All predictions are processed locally without exposure to third-party APIs.")

with tab_single:
    st.header("Predict Single Customer Risk")
    st.markdown("Enter the customer's recent behavioral metrics to generate a real-time risk profile.")
    
    col1, col2 = st.columns(2)
    with col1:
        tenure = st.number_input("Tenure (Months on platform)", min_value=0, value=4)
        complain = st.selectbox("Did they complain in the last month?", [0, 1], index=1)
        cashback = st.number_input("Average Cashback Amount (INR)", min_value=0.0, value=500.0)
        city_tier = st.selectbox("City Tier (1 = Metro, 3 = Rural)", [1, 2, 3])
    with col2:
        last_order = st.number_input("Days Since Last Order", min_value=0, value=10)
        sat_score = st.slider("Latest Satisfaction Score", 1, 5, 3)
        order_count = st.number_input("Total Order Count", min_value=1, value=2)
        
    if st.button("Predict Risk Profile", type="primary"):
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
            with st.spinner("Analyzing risk profile..."):
                res = requests.post(f"{API_URL}/predict", json=payload)
            if res.status_code == 200:
                data = res.json()
                
                st.markdown("---")
                risk_color = "red" if data['risk_tier'] == "High" else "orange" if data['risk_tier'] == "Medium" else "green"
                st.markdown(f"<h3 style='color: {risk_color}'>Churn Probability: {data['churn_probability']:.2%}</h3>", unsafe_allow_html=True)
                
                st.write(f"**Assigned Segment:** {data['assigned_segment']}")
                
                st.subheader("Top Contributing Factors")
                st.info("Primary variables driving this risk assessment:")
                st.json(data['contributing_factors'])
            else:
                st.error(f"Error: {res.text}")
        except Exception as e:
            st.error(f"System Connection Error: {e}. Please ensure the backend service is operational.")

with tab_batch:
    st.header("Batch Processing (Daily Cohort)")
    st.markdown("Upload a CSV export of active users to process bulk scoring.")
    
    # Generate Dummy Data for Demo
    demo_df = pd.DataFrame([
        {"CustomerID": "CUST-001", "Tenure": 12, "Complain": 0, "CashbackAmount": 200.5, "CityTier": 1, "DaySinceLastOrder": 2, "SatisfactionScore": 5, "OrderCount": 15},
        {"CustomerID": "CUST-002", "Tenure": 2, "Complain": 1, "CashbackAmount": 50.0, "CityTier": 3, "DaySinceLastOrder": 45, "SatisfactionScore": 2, "OrderCount": 1},
        {"CustomerID": "CUST-003", "Tenure": 24, "Complain": 0, "CashbackAmount": 500.0, "CityTier": 1, "DaySinceLastOrder": 15, "SatisfactionScore": 4, "OrderCount": 8}
    ])
    demo_csv = demo_df.to_csv(index=False)
    
    st.download_button(
        label="Download Demo Template CSV",
        data=demo_csv,
        file_name="demo_batch_upload.csv",
        mime="text/csv"
    )
    
    st.markdown("---")
    uploaded_file = st.file_uploader("Upload CSV Data", type=['csv'])
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write(f"Loaded {len(df)} records.")
        
        if st.button("Execute Batch Scoring", type="primary"):
            results = []
            progress_bar = st.progress(0)
            for i, row in df.iterrows():
                try:
                    payload = row.to_dict()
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
                "Download Scored Dataset",
                final_df.to_csv(index=False),
                "scored_customers_output.csv",
                "text/csv"
            )

with tab_roi:
    st.header("Business ROI Simulator")
    st.markdown("Model the financial impact of retention strategies based on algorithm performance.")
    
    clv = st.slider("Average Customer LTV (INR)", min_value=1000, max_value=50000, value=15000, step=1000)
    offer_cost = st.slider("Cost of Retention Offer / Intervention (INR)", min_value=0, max_value=2000, value=500, step=50)
    
    st.info("Simulation Parameters: 1,000 active users, 15% baseline churn rate.")
    
    # 91% recall from our model training, 20% False Positive Rate
    tp = 150 * 0.91 
    fp = 850 * 0.20 
    
    net_profit = (tp * clv) - (fp * offer_cost)
    st.metric(label="Estimated Net Monthly Profit via Intervention", value=f"INR {net_profit:,.2f}")
    
    if net_profit > 0:
        st.success("STATUS: POSITIVE ROI. The current model threshold supports profitable intervention.")
    else:
        st.error("STATUS: NEGATIVE ROI. Intervention costs exceed retained value. Adjust strategy.")
