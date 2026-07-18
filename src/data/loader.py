import pandas as pd
from typing import Union
from pathlib import Path

def load_data(file_path: Union[str, Path]) -> pd.DataFrame:
    """Loads dataset from CSV or Excel."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found at {path}")
    
    if path.suffix == '.csv':
        return pd.read_csv(path)
    elif path.suffix in ['.xls', '.xlsx']:
        return pd.read_excel(path)
    else:
        raise ValueError("Unsupported file format. Please provide .csv or .xlsx")
