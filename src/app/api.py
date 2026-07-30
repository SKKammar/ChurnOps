from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
import logging
from src.data.validator import CustomerSchema
from src.models.predict import ChurnPredictor
from src.models.explainer import ModelExplainer
from src.clustering.segmenter import CustomerSegmenter

app = FastAPI(title="ChurnOps API", version="1.0.0")

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load models on startup
predictor = None
explainer = None
segmenter = None

@app.on_event("startup")
def load_models():
    global predictor, explainer, segmenter
    try:
        predictor = ChurnPredictor()
        explainer = ModelExplainer(predictor.pipeline)
        segmenter = CustomerSegmenter()
        logger.info("Models loaded successfully.")
    except Exception as e:
        logger.error(f"Error loading models: {e}")

@app.get("/health")
def health_check():
    """Liveness probe."""
    if predictor and predictor.pipeline:
        return {"status": "ok", "model_loaded": True}
    return {"status": "degraded", "model_loaded": False}

@app.post("/predict")
def predict_churn(customer: CustomerSchema):
    """Predicts churn probability and explains the prediction."""
    if not predictor or not predictor.pipeline:
        raise HTTPException(status_code=503, detail="Model not loaded")
        
    # Convert validated pydantic object to dict, keeping all fields (even None) for the imputer
    customer_dict = customer.dict()
    
    try:
        # Prediction
        prediction_result = predictor.predict(customer_dict)
        
        # Explanation
        import pandas as pd
        df_single = pd.DataFrame([customer_dict])
        
        # We need to run Feature Builder before Explainer because explainer uses preprocessor
        from src.features.builder import FeatureBuilder
        fb = FeatureBuilder()
        df_single_fb = fb.transform(df_single)
        
        explanations = explainer.explain(df_single_fb)
        
        # Segmentation
        segment = segmenter.predict_segment(customer_dict)
        
        return {
            "churn_probability": prediction_result["churn_probability"],
            "churn_prediction": prediction_result["churn_prediction"],
            "risk_tier": prediction_result["risk_tier"],
            "contributing_factors": explanations,
            "assigned_segment": segment
        }
        
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
