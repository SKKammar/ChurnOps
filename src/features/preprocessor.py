from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np

class Winsorizer(BaseEstimator, TransformerMixin):
    """Caps extreme outliers using 3x IQR rule to prevent erratic predictions."""
    def __init__(self, multiplier=3.0):
        self.multiplier = multiplier
        self.bounds = {}

    def fit(self, X, y=None):
        for col in X.columns:
            if np.issubdtype(X[col].dtype, np.number):
                q1 = X[col].quantile(0.25)
                q3 = X[col].quantile(0.75)
                iqr = q3 - q1
                self.bounds[col] = (q1 - self.multiplier * iqr, q3 + self.multiplier * iqr)
        return self

    def transform(self, X, y=None):
        X_new = X.copy()
        for col, (lower, upper) in self.bounds.items():
            if col in X_new.columns:
                X_new[col] = np.clip(X_new[col], lower, upper)
        return X_new

def get_preprocessor(numerical_cols, categorical_cols):
    """Returns the sklearn Pipeline for preprocessing."""
    
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')), # Handles nulls robustly
        ('winsorizer', Winsorizer()),                 # Capping extreme outliers
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)) # Graceful new categories
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numerical_cols),
            ('cat', categorical_transformer, categorical_cols)
        ])
        
    return preprocessor
