# Production Readiness Checklist

This document details the operational logic and edge-case handling for the ChurnOps prediction system in a live environment.

## 1. Retraining Cadence
**Q: How often is the model retrained?**
- **A:** The model is scheduled to be retrained **Monthly** via an automated CI/CD pipeline (e.g., GitHub Actions). Retraining is also triggered automatically if the Data Drift monitor detects significant distribution shifts (PSI > 0.2) in incoming daily feature batches.

## 2. Schema Evolution & Integrity
**Q: What happens if the data source schema changes?**
- **A:** All incoming data (both for training and live API inference) passes through a strict Pydantic validation schema (`src/data/validator.py`). If the upstream data adds an unexpected column, or changes a column type (e.g., `Age` from int to string), the API returns a clear HTTP 422 Unprocessable Entity error, logging exactly which field failed validation. The system will *not* silently ingest corrupted data.

## 3. Alerting & Consumption
**Q: How is the retention team alerted to high-risk customers?**
- **A:** The primary consumption method is via the Streamlit dashboard (`ChurnOps Dashboard`). The retention team uses the **Batch Upload** tab to score the daily active user cohort. The app generates a downloadable `high_risk_list.csv` sorted by highest risk, containing only users exceeding the optimized probability threshold. Additionally, integrating the `/predict` endpoint directly into the CRM can enable real-time flagging on customer profiles.

## 4. Edge Case Resilience
- **Missing Categoricals:** New categorical values (e.g., a new "PreferredPaymentMode") not seen during training are handled gracefully via `sklearn.preprocessing.OneHotEncoder(handle_unknown='ignore')`.
- **Missing Numerical Values:** If an API payload omits a numeric field like `Tenure`, the preprocessing pipeline applies `SimpleImputer` using the median value *from the original training set*.
- **Extreme Outliers:** Values exceeding 3x the Interquartile Range (e.g., massive cashback amounts) are capped using Winsorization before reaching the XGBoost model to prevent erratic probability spikes.
- **Cold Starts:** Brand-new customers with 0 tenure or missing historical order data are safely imputed and scored, allowing the model to leverage demographic/signup features (like CityTier or Gender) for an initial baseline prediction.
