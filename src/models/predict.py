import joblib
import json
import pandas as pd
from pathlib import Path

class ChurnPredictor:
    def __init__(self, model_dir="models"):
        self.model_dir = Path(model_dir)
        self.pipeline = None
        self.metrics = None
        self.load_model()
        
    def load_model(self):
        pipeline_path = self.model_dir / "pipeline.joblib"
        metrics_path = self.model_dir / "model_metrics.json"
        
        if pipeline_path.exists():
            self.pipeline = joblib.load(pipeline_path)
        if metrics_path.exists():
            with open(metrics_path, 'r') as f:
                self.metrics = json.load(f)
                
    def predict(self, input_data: dict) -> dict:
        if self.pipeline is None:
            raise ValueError("Model not loaded.")
            
        df = pd.DataFrame([input_data])
        
        # Apply Feature Builder directly because it's not inside ImbPipeline in trainer (it was applied before)
        # Wait, in the trainer, I applied FeatureBuilder BEFORE the pipeline. 
        # For production, we must apply it here or integrate it into the pipeline.
        from src.features.builder import FeatureBuilder
        fb = FeatureBuilder()
        df = fb.transform(df)
        
        prob = self.pipeline.predict_proba(df)[0, 1]
        
        threshold = self.metrics.get('optimal_threshold', 0.5) if self.metrics else 0.5
        prediction = 1 if prob >= threshold else 0
        
        if prob > 0.7:
            risk = "High"
        elif prob > 0.3:
            risk = "Medium"
        else:
            risk = "Low"
            
        return {
            "churn_probability": float(prob),
            "churn_prediction": int(prediction),
            "risk_tier": risk
        }
