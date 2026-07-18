import pandas as pd
import numpy as np
from src.features.preprocessor import get_preprocessor

def test_preprocessor_imputation():
    """Test if median and most frequent imputation works."""
    df = pd.DataFrame({
        'Tenure': [1, 2, np.nan, 4, 5],
        'Gender': ['Male', 'Female', 'Female', np.nan, 'Male']
    })
    
    preprocessor = get_preprocessor(numerical_cols=['Tenure'], categorical_cols=['Gender'])
    transformed = preprocessor.fit_transform(df)
    
    # Check if NaN is removed
    assert not np.isnan(transformed).any()
    
def test_preprocessor_winsorization():
    """Test if outliers are capped."""
    df = pd.DataFrame({
        'CashbackAmount': [100, 150, 120, 110, 5000] # 5000 is outlier
    })
    
    preprocessor = get_preprocessor(numerical_cols=['CashbackAmount'], categorical_cols=[])
    transformed = preprocessor.fit_transform(df)
    
    # Scaled value of the capped outlier should not be absurdly high
    assert transformed.max() < 10
