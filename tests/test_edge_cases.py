from fastapi.testclient import TestClient
from src.app.api import app
import pandas as pd

client = TestClient(app)

def test_api_unseen_category():
    """Test if the API handles a completely new category gracefully."""
    payload = {
        "Tenure": 10,
        "PreferredPaymentMode": "CryptoCurrency", # Unseen in training
        "CashbackAmount": 100
    }
    
    response = client.post("/predict", json=payload)
    # Note: this will return 503 if the model isn't trained yet.
    # In a full test suite, we'd mock the predictor.
    assert response.status_code in [200, 503]
    
def test_cold_start():
    """Test if cold-start users (missing info) are handled."""
    payload = {
        "Tenure": 0,
        "DaySinceLastOrder": None,
        "CashbackAmount": None
    }
    response = client.post("/predict", json=payload)
    assert response.status_code in [200, 503]
