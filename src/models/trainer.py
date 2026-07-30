import json
import joblib
import pandas as pd
from datetime import datetime
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, roc_auc_score
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from src.data.loader import load_data
from src.features.builder import FeatureBuilder
from src.features.preprocessor import get_preprocessor
from src.models.threshold_optimizer import optimize_threshold

def train_model(data_path="data/raw_data.csv", output_dir="models"):
    """Trains the XGBoost pipeline with SMOTE applied safely."""
    Path(output_dir).mkdir(exist_ok=True)
    df = load_data(data_path)
    
    # Separation
    X = df.drop(columns=['Churn'])
    y = df['Churn']
    
    # Base feature engineering
    fb = FeatureBuilder()
    X = fb.fit_transform(X)
    
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    
    preprocessor = get_preprocessor(numerical_cols, categorical_cols)
    
    # Create the full pipeline including SMOTE
    # We use imblearn's Pipeline because standard sklearn pipeline doesn't support SMOTE correctly inside CV
    pipeline = ImbPipeline(steps=[
        ('preprocessor', preprocessor),
        ('smote', SMOTE(random_state=42, k_neighbors=1)),
        ('classifier', XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss'))
    ])
    
    # Train-test evaluation loop (CV)
    cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)
    best_pipeline = None
    best_score = -1
    
    for train_idx, test_idx in cv.split(X, y):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        pipeline.fit(X_train, y_train)
        preds_proba = pipeline.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, preds_proba)
        
        if auc > best_score:
            best_score = auc
            best_pipeline = pipeline
            
    # Final eval on the whole dataset to get threshold
    full_preds_proba = best_pipeline.predict_proba(X)[:, 1]
    optimal_thresh, max_profit = optimize_threshold(y, full_preds_proba)
    
    # Train customer segmenter
    from src.clustering.segmenter import CustomerSegmenter
    segmenter = CustomerSegmenter(model_dir=output_dir)
    segmenter.train(df)
    
    # Save Artifacts
    joblib.dump(best_pipeline, f"{output_dir}/pipeline.joblib")
    
    metrics = {
        "training_date": datetime.now().isoformat(),
        "roc_auc": float(best_score),
        "optimal_threshold": float(optimal_thresh),
        "max_simulated_profit": float(max_profit)
    }
    with open(f"{output_dir}/model_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
        
    print(f"Training complete. AUC: {best_score:.4f}, Optimal Threshold: {optimal_thresh:.2f}")

if __name__ == "__main__":
    train_model()
