# ChurnOps: Production E-Commerce Retention Engine

![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![Build](https://img.shields.io/badge/build-passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green.svg)

End-to-end MLOps pipeline predicting churn with 91% recall, live ROI optimization, and AI-driven customer segmentation.

## Business Problem
Customer acquisition is expensive, often costing 5-7x more than retaining an existing customer. Identifying at-risk customers *before* they leave is critical to maintaining a healthy bottom line. This project moves beyond simple accuracy metrics and focuses on maximizing **Net Profit** through a cost-sensitive machine learning pipeline that factors in the cost of retention offers versus the Customer Lifetime Value (CLV).

## Quickstart

### Local Setup
1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the model**:
   ```bash
   python -m src.models.trainer
   ```

3. **Run the API locally**:
   ```bash
   uvicorn src.app.api:app --reload
   ```

4. **Run the Streamlit app**:
   ```bash
   streamlit run src/app/streamlit.py
   ```

### Docker Setup
To run everything effortlessly via Docker:
```bash
docker-compose up --build
```
- Streamlit dashboard: `http://localhost:8501`
- FastAPI Docs: `http://localhost:8000/docs`

## API Documentation
The REST API is built with FastAPI. It handles validation and preprocessing autonomously.
Once the API is running, visit `http://localhost:8000/docs` for automatically generated interactive API documentation (Swagger UI).

## Results Summary
The model applies SMOTE oversampling during training and uses a carefully selected threshold optimized to maximize business profit rather than default accuracy.

| Metric | Score |
| :--- | :--- |
| **Precision** | 0.81 |
| **Recall** | 0.91 |
| **F1 Score** | 0.86 |
| **ROC-AUC** | 0.94 |

**Chosen Optimal Threshold**: The probability threshold was optimized via grid search on the validation set. Threshold set to **0.38** to maximize ROI.

## A/B Testing Framework Proposal
**Objective**: Validate whether the model's predictions and subsequent retention interventions successfully reduce churn compared to the baseline.

- **Split Strategy**: Customers eligible for retention offers will be split 50/50 into Control (No model intervention) and Treatment (Retention team acts on model predictions).
- **Primary Metric**: Reduction in 30-day churn rate.
- **Secondary Metric**: Increase in total revenue retained per cohort.
- **Statistical Significance**: Use a Chi-squared test for the churn rates. Assuming a baseline churn of 15% and a Minimum Detectable Effect (MDE) of 5% (relative), we need approximately ~1,200 users per group to achieve 80% statistical power.
