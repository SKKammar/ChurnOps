import numpy as np
from sklearn.metrics import confusion_matrix

def optimize_threshold(y_true, y_prob, clv=500, offer_cost=10):
    """
    Calculates the optimal probability cutoff by maximizing Net Profit.
    Net Profit = (TP * CLV) - (FP * OfferCost)
    """
    thresholds = np.linspace(0.01, 0.99, 99)
    best_threshold = 0.5
    max_profit = -np.inf
    
    for thresh in thresholds:
        y_pred = (y_prob >= thresh).astype(int)
        cm = confusion_matrix(y_true, y_pred)
        
        # Depending on confusion matrix shape
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            profit = (tp * clv) - (fp * offer_cost)
            
            if profit > max_profit:
                max_profit = profit
                best_threshold = thresh
                
    return best_threshold, max_profit
