from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np

class FeatureBuilder(BaseEstimator, TransformerMixin):
    """
    Constructs new features avoiding data leakage. 
    Applied *before* imputation and scaling.
    """
    def __init__(self):
        pass
        
    def fit(self, X, y=None):
        return self
        
    def transform(self, X, y=None):
        X_new = X.copy()
        
        # Prevent data leakage: Drop CustomerID
        if 'CustomerID' in X_new.columns:
            X_new = X_new.drop(columns=['CustomerID'])
            
        # Example feature: ComplainTenureRatio
        # Add 1 to Tenure to avoid division by zero
        if 'Complain' in X_new.columns and 'Tenure' in X_new.columns:
            X_new['ComplainTenureRatio'] = X_new['Complain'] / (X_new['Tenure'].fillna(0) + 1)
            
        # Example feature: AvgOrderValue (assuming CashbackAmount is a proxy for spend)
        if 'CashbackAmount' in X_new.columns and 'OrderCount' in X_new.columns:
            X_new['AvgOrderValueProxy'] = X_new['CashbackAmount'] / (X_new['OrderCount'].fillna(1))
            
        return X_new
