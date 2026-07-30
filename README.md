# ChurnOps: Enterprise E-Commerce Retention Engine

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-00a393)
![Streamlit](https://img.shields.io/badge/Streamlit-1.25%2B-FF4B4B)
![XGBoost](https://img.shields.io/badge/XGBoost-Latest-orange)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Latest-yellow)

ChurnOps is an end-to-end Machine Learning ecosystem designed for the Indian e-commerce market. It identifies at-risk customers before they churn, provides AI-driven explanations for their behavior, segments them into actionable cohorts, and simulates the financial ROI of retention campaigns.

## 🚀 Key Features

*   **Predictive ML Pipeline:** Uses an **XGBoost Classifier** integrated with **SMOTE** (Synthetic Minority Over-sampling Technique) to handle severe class imbalances common in churn data.
*   **AI Explainability (XAI):** Implements **SHAP** (SHapley Additive exPlanations) to dynamically identify the top 3 contributing factors driving an individual customer's churn score (e.g., *High Complaints*, *Low Tenure*).
*   **Automated Segmentation:** Utilizes **K-Means Clustering** to assign at-risk users to targeted cohorts (e.g., *High-Value Loyalists*, *Discount Seekers*), allowing marketing teams to personalize their outreach.
*   **Business ROI Simulator:** A dynamic financial modeling tool that calculates the Net Monthly Profit of retention interventions by weighing Customer Lifetime Value (CLV) against intervention costs and model accuracy.
*   **Enterprise-Grade Preprocessing:** Features a custom `Winsorizer` to cap statistical outliers and prevent erratic predictions, alongside robust median/mode imputation.
*   **Microservices Architecture:** 
    *   **Backend:** High-performance RESTful API built with **FastAPI**.
    *   **Frontend:** Clean, corporate-styled interactive dashboard built with **Streamlit**.

---

## 📁 Project Structure & Functions

The repository is modularly designed following MLOps best practices:

```text
ChurnOps/
│
├── data/
│   └── raw_data.csv                 # 5,000-row synthetic, highly-correlated e-commerce dataset
│
├── models/                          # Serialized .joblib artifacts
│   ├── pipeline.joblib              # Full XGBoost + Preprocessing pipeline
│   ├── kmeans.joblib                # K-Means clustering model
│   └── model_metrics.json           # Automated training evaluation metrics (AUC, Threshold)
│
├── src/
│   ├── app/
│   │   ├── api.py                   # FastAPI application & REST endpoints
│   │   └── streamlit.py             # Streamlit dashboard & UI logic
│   │
│   ├── clustering/
│   │   └── segmenter.py             # K-Means implementation & scaler logic
│   │
│   ├── data/
│   │   └── loader.py                # Data ingestion utilities
│   │
│   ├── features/
│   │   ├── builder.py               # Feature Engineering (e.g., ComplainTenureRatio)
│   │   └── preprocessor.py          # Custom Winsorizer, Imputers, & ColumnTransformers
│   │
│   └── models/
│       ├── explainer.py             # SHAP TreeExplainer integration for AI Explainability
│       ├── threshold_optimizer.py   # Precision/Recall threshold tuning for max profit
│       └── trainer.py               # Main execution script for the entire training pipeline
│
├── generate_realistic_data.py       # Script to generate the 5,000-row synthetic dataset
├── requirements.txt                 # Dependency tracking
└── run.bat                          # One-click local startup script for Windows
```

---

## 🛠️ Core Machine Learning Components

### 1. The Preprocessor (`src/features/preprocessor.py`)
Handles raw data ingestion securely. It passes numerical columns through a `SimpleImputer(median)` -> custom `Winsorizer` (to cap 3x IQR outliers) -> `StandardScaler`. Categorical columns pass through a mode Imputer -> `OneHotEncoder`. Crucially, it dynamically tracks column names through the entire transformation matrix for downstream SHAP explainability.

### 2. The Trainer (`src/models/trainer.py`)
Executes a `StratifiedKFold` cross-validation loop. Because SMOTE must only be applied to training folds (not validation folds) to prevent data leakage, it utilizes `imblearn.pipeline` instead of standard `sklearn` pipelines. It evaluates via ROC-AUC and exports the finalized `pipeline.joblib`.

### 3. The Explainer (`src/models/explainer.py`)
Extracts the raw XGBoost estimator from the serialized pipeline and feeds it into `shap.TreeExplainer`. When a prediction is requested, it transforms the raw user input, calculates the SHAP values, and maps the top 3 absolute values back to the human-readable feature names.

### 4. The Segmenter (`src/clustering/segmenter.py`)
A secondary unsupervised learning pipeline. After the primary XGBoost model calculates churn risk, the Segmenter uses a pre-trained K-Means algorithm to group the user into cohorts like *At-Risk New Customers* or *High-Value Loyalists* based on multidimensional similarities.

---

## 🚦 REST API Endpoints

The FastAPI backend exposes the following primary endpoints:

*   **`GET /`** - Health check. Returns `{"status": "ChurnOps API is running"}`.
*   **`POST /predict`**
    *   **Payload:** Expects a JSON object matching the `CustomerData` Pydantic model (Tenure, SatisfactionScore, Complain, etc.).
    *   **Response:** Returns a JSON object containing:
        *   `churn_probability`: Float (e.g., 0.5744)
        *   `risk_tier`: String (`High`, `Medium`, `Low`)
        *   `contributing_factors`: Dictionary of the top 3 SHAP feature impacts.
        *   `assigned_segment`: String (The assigned K-Means cluster name).

---

## 💻 Local Setup & Execution

1. Clone the repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Execute the startup script to bypass Windows execution policies and start the microservices:
   ```cmd
   .\run.bat
   ```
4. Access the Streamlit Dashboard at `http://localhost:8501`.
5. Access the FastAPI Swagger Documentation at `http://127.0.0.1:8000/docs`.

---

**Developed for Enterprise E-Commerce Retention Operations.**
