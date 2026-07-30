import streamlit as st
import requests
import pandas as pd
import json

st.set_page_config(page_title="ChurnOps Dashboard", layout="wide")
API_URL = "http://localhost:8000"

# --- Formal CSS Styling ---
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background-color: #F8F9FA;
    }
    
    /* Typographic adjustments */
    h1, h2, h3, h4, h5, h6 {
        color: #1A365D;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    
    /* Clean, solid card styling for the guide and containers */
    .corporate-card {
        background-color: #FFFFFF;
        padding: 25px;
        border: 1px solid #E2E8F0;
        border-radius: 4px;
        margin-bottom: 30px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        color: #2D3748;
    }
    
    .corporate-card h3 {
        margin-top: 0;
        border-bottom: 2px solid #E2E8F0;
        padding-bottom: 10px;
        color: #2B6CB0;
    }
    
    .corporate-card h4 {
        margin-top: 20px;
        color: #4A5568;
    }
    
    /* Subdued metrics */
    div[data-testid="stMetricValue"] {
        color: #2C5282;
    }
</style>
""", unsafe_allow_html=True)

st.title("ChurnOps: Enterprise Retention Engine")

# --- Expanded Business Guide ---
st.markdown("""
<div class="corporate-card">
    <h3>Executive Summary & User Guide</h3>
    
    <h4>1. Business Objective</h4>
    <p>Customer acquisition in the Indian e-commerce market is increasingly expensive. Blindly distributing discounts to all users degrades profit margins, while taking no action leads to the loss of high-value shoppers. This application provides a targeted, data-driven approach to customer retention.</p>
    
    <h4>2. Core Capabilities</h4>
    <ul>
        <li><strong>Risk Prediction:</strong> Utilizes an XGBoost machine learning model trained on historical behavioral data to calculate the exact probability of customer churn.</li>
        <li><strong>AI Explainability:</strong> Employs SHAP (SHapley Additive exPlanations) to isolate the specific features driving a customer's risk score, enabling targeted interventions.</li>
        <li><strong>Automated Segmentation:</strong> Uses K-Means clustering to categorize at-risk users into distinct cohorts (e.g., High-Value Loyalists vs. Discount Seekers).</li>
        <li><strong>ROI Optimization:</strong> Calculates the expected financial impact (in INR) of retention campaigns by weighing Customer Lifetime Value (CLV) against intervention costs.</li>
    </ul>

    <h4>3. Operational Security & Privacy</h4>
    <p>This system runs entirely on internal infrastructure. No customer personally identifiable information (PII) is required for inference—only anonymized behavioral metrics (e.g., tenure, order count). All predictions are processed locally without exposure to third-party APIs.</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["Single Predictor", "Batch Processing", "Business ROI Calculator"])

with tab1:
    st.header("Predict Single Customer Risk")
    st.markdown("Enter the customer's recent behavioral metrics to generate a real-time risk profile.")
    
    st.markdown('<div class="corporate-card">', unsafe_allow_html=True)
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
                
                st.markdown("<hr/>", unsafe_allow_html=True)
                # Visual Risk Indicator
                risk_color = "#E53E3E" if data['risk_tier'] == "High" else "#DD6B20" if data['risk_tier'] == "Medium" else "#38A169"
                st.markdown(f"<h3 style='color: {risk_color}'>Churn Probability: {data['churn_probability']:.2%}</h3>", unsafe_allow_html=True)
                
                st.write(f"**Assigned Segment:** {data['assigned_segment']}")
                
                st.subheader("Top Contributing Factors")
                st.info("Primary variables driving this risk assessment:")
                st.json(data['contributing_factors'])
            else:
                st.error(f"Error: {res.text}")
        except Exception as e:
            st.error(f"System Connection Error: {e}. Please ensure the backend service is operational.")
    st.markdown('</div>', unsafe_allow_html=True)

with tab2:
    st.header("Batch Processing (Daily Cohort)")
    st.markdown("Upload a CSV export of active users to process bulk scoring.")
    
    st.markdown('<div class="corporate-card">', unsafe_allow_html=True)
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
                "scored_customers.csv",
                "text/csv"
            )
    st.markdown('</div>', unsafe_allow_html=True)

with tab3:
    st.header("Business ROI Calculator")
    st.markdown("Model the financial impact of retention strategies based on algorithm performance.")
    
    st.markdown('<div class="corporate-card">', unsafe_allow_html=True)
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
    st.markdown('</div>', unsafe_allow_html=True)
