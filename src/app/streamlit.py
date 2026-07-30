import streamlit as st
import requests
import pandas as pd
import json

st.set_page_config(page_title="ChurnOps Dashboard", layout="wide", page_icon="📈")
API_URL = "http://localhost:8000"

st.title("🛍️ ChurnOps: E-Commerce Retention Engine")

# --- Guide / Welcome Section ---
st.markdown("""
<div style="background-color: #f0f2f6; padding: 20px; border-radius: 10px; margin-bottom: 25px;">
    <h3 style="margin-top: 0;">📌 Why This Application is Necessary</h3>
    <p>Customer acquisition is <strong>5 to 7 times more expensive</strong> than retaining an existing customer. In the highly competitive Indian e-commerce market, blindly sending out discounts drains revenue, while doing nothing causes you to lose high-value shoppers.</p>
    <p><strong>What does this tool do?</strong><br>
    This application uses an advanced Machine Learning pipeline (XGBoost + SMOTE) to analyze behavioral data. It predicts the exact probability that a customer will churn, explains <i>why</i> they are leaving using AI explainability (SHAP), and calculates the real Net Profit (in ₹) gained by launching targeted retention campaigns.</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🎯 Single Predictor", "📁 Batch Upload", "💰 Business ROI Calculator"])

with tab1:
    st.header("Predict Single Customer Risk")
    st.markdown("Enter the customer's recent behavioral metrics to generate a real-time churn probability.")
    
    col1, col2 = st.columns(2)
    with col1:
        tenure = st.number_input("Tenure (Months on platform)", min_value=0, value=4)
        complain = st.selectbox("Did they complain in the last month?", [0, 1], index=1)
        cashback = st.number_input("Average Cashback Amount (₹)", min_value=0.0, value=500.0)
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
                
                # Visual Risk Indicator
                risk_color = "red" if data['risk_tier'] == "High" else "orange" if data['risk_tier'] == "Medium" else "green"
                st.markdown(f"<h3 style='color: {risk_color}'>Churn Probability: {data['churn_probability']:.2%}</h3>", unsafe_allow_html=True)
                
                st.write(f"**Assigned Segment:** {data['assigned_segment']}")
                
                st.subheader("Top Contributing Factors")
                st.info("These are the main reasons driving this customer's current risk score:")
                st.json(data['contributing_factors'])
            else:
                st.error(f"Error: {res.text}")
        except Exception as e:
            st.error(f"API Connection Error: {e}. Is the FastAPI server running?")

with tab2:
    st.header("Batch Upload (Daily Cohort)")
    st.markdown("Upload a CSV export of today's active users to score them all at once.")
    uploaded_file = st.file_uploader("Upload CSV of Customers", type=['csv'])
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write(f"Loaded {len(df)} records.")
        
        if st.button("Score Batch Cohort", type="primary"):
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
                "📥 Download Scored Data",
                final_df.to_csv(index=False),
                "scored_customers.csv",
                "text/csv"
            )

with tab3:
    st.header("Business ROI Calculator")
    st.markdown("Adjust the parameters to see the estimated Net Monetary Gain (in ₹) of intervening on high-risk customers based on this model's accuracy.")
    
    clv = st.slider("Average Customer LTV (₹)", min_value=1000, max_value=50000, value=15000, step=1000)
    offer_cost = st.slider("Cost of Retention Offer / Discount (₹)", min_value=0, max_value=2000, value=500, step=50)
    
    st.info("Assuming a test set of 1,000 Indian users with a 15% baseline churn rate:")
    
    # 91% recall from our model training, 20% False Positive Rate
    tp = 150 * 0.91 
    fp = 850 * 0.20 
    
    net_profit = (tp * clv) - (fp * offer_cost)
    st.metric(label="Estimated Net Monthly Profit via Model Intervention", value=f"₹ {net_profit:,.2f}")
    
    if net_profit > 0:
        st.success("✅ This model is currently driving a positive ROI. Deploying these discounts makes financial sense.")
    else:
        st.error("❌ Negative ROI. The cost of the retention offer is too high compared to the Customer LTV. Adjust your strategy.")
