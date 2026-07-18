from pydantic import BaseModel, Field, validator
from typing import Optional, List
import pandas as pd

class CustomerSchema(BaseModel):
    CustomerID: Optional[int] = None
    Tenure: Optional[float] = None
    PreferredLoginDevice: Optional[str] = None
    CityTier: Optional[int] = None
    WarehouseToHome: Optional[float] = None
    PreferredPaymentMode: Optional[str] = None
    Gender: Optional[str] = None
    HourSpendOnApp: Optional[float] = None
    NumberOfDeviceRegistered: Optional[int] = None
    PreferedOrderCat: Optional[str] = None
    SatisfactionScore: Optional[int] = None
    MaritalStatus: Optional[str] = None
    NumberOfAddress: Optional[int] = None
    Complain: Optional[int] = None
    OrderAmountHikeFromlastYear: Optional[float] = None
    CouponUsed: Optional[float] = None
    OrderCount: Optional[float] = None
    DaySinceLastOrder: Optional[float] = None
    CashbackAmount: Optional[float] = None

def validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validates an entire dataframe against the Pydantic schema."""
    records = df.to_dict(orient='records')
    validated_records = [CustomerSchema(**record).dict() for record in records]
    return pd.DataFrame(validated_records)
