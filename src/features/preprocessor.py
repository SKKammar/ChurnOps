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
        import pandas as pd
        # X is usually a numpy array here because it comes after SimpleImputer
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        for col_idx in range(X.shape[1]):
            col_data = X[:, col_idx]
            q1 = np.percentile(col_data, 25)
            q3 = np.percentile(col_data, 75)
            iqr = q3 - q1
            self.bounds[col_idx] = (q1 - self.multiplier * iqr, q3 + self.multiplier * iqr)
        return self

    def transform(self, X, y=None):
        import pandas as pd
        is_df = isinstance(X, pd.DataFrame)
        if is_df:
            X_new = X.values.copy()
        else:
            X_new = X.copy()
            
        for col_idx, (lower, upper) in self.bounds.items():
            if col_idx < X_new.shape[1]:
                X_new[:, col_idx] = np.clip(X_new[:, col_idx], lower, upper)
                
        if is_df:
            return pd.DataFrame(X_new, columns=X.columns, index=X.index)
        return X_new
        
    def get_feature_names_out(self, input_features=None):
        return input_features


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
