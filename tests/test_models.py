import numpy as np
from src.models.threshold_optimizer import optimize_threshold

def test_optimize_threshold():
    """Test ROI threshold optimization logic."""
    y_true = np.array([0, 0, 1, 1, 1, 0, 0, 1, 0, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9, 0.4, 0.3, 0.7, 0.6, 0.2, 0.85])
    
    thresh, profit = optimize_threshold(y_true, y_prob, clv=500, offer_cost=10)
    
    assert 0.01 <= thresh <= 0.99
    assert profit > 0
