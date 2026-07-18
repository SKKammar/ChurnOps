import pandas as pd
import numpy as np

def generate_ecommerce_data(n_samples=5000):
    np.random.seed(42)
    
    data = {
        'CustomerID': range(1, n_samples + 1),
        'Tenure': np.random.choice([np.nan, 0, 1, 5, 10, 20, 50], size=n_samples, p=[0.05, 0.1, 0.2, 0.3, 0.2, 0.1, 0.05]),
        'PreferredLoginDevice': np.random.choice(['Mobile Phone', 'Computer', 'Phone'], size=n_samples),
        'CityTier': np.random.choice([1, 2, 3], size=n_samples),
        'WarehouseToHome': np.random.uniform(5, 120, size=n_samples),
        'PreferredPaymentMode': np.random.choice(['Debit Card', 'Credit Card', 'E wallet', 'UPI', 'Cash on Delivery'], size=n_samples),
        'Gender': np.random.choice(['Male', 'Female'], size=n_samples),
        'HourSpendOnApp': np.random.choice([np.nan, 1, 2, 3, 4], size=n_samples, p=[0.05, 0.2, 0.4, 0.2, 0.15]),
        'NumberOfDeviceRegistered': np.random.choice([1, 2, 3, 4, 5], size=n_samples),
        'PreferedOrderCat': np.random.choice(['Laptop & Accessory', 'Mobile', 'Mobile Phone', 'Others', 'Fashion', 'Grocery'], size=n_samples),
        'SatisfactionScore': np.random.choice([1, 2, 3, 4, 5], size=n_samples),
        'MaritalStatus': np.random.choice(['Single', 'Married', 'Divorced'], size=n_samples),
        'NumberOfAddress': np.random.choice([1, 2, 3, 4, 5, 10, 20], size=n_samples, p=[0.3, 0.3, 0.2, 0.1, 0.05, 0.04, 0.01]),
        'Complain': np.random.choice([0, 1], size=n_samples, p=[0.7, 0.3]),
        'OrderAmountHikeFromlastYear': np.random.uniform(10, 25, size=n_samples),
        'CouponUsed': np.random.choice([np.nan, 0, 1, 2, 5, 10], size=n_samples, p=[0.1, 0.3, 0.3, 0.15, 0.1, 0.05]),
        'OrderCount': np.random.choice([np.nan, 1, 2, 5, 10, 15], size=n_samples, p=[0.05, 0.2, 0.3, 0.2, 0.15, 0.1]),
        'DaySinceLastOrder': np.random.choice([np.nan, 0, 1, 5, 10, 20, 30], size=n_samples, p=[0.05, 0.1, 0.2, 0.3, 0.2, 0.1, 0.05]),
        'CashbackAmount': np.random.uniform(0, 300, size=n_samples)
    }
    
    df = pd.DataFrame(data)
    
    # Introduce outliers in CashbackAmount
    outlier_idx = np.random.choice(df.index, size=50, replace=False)
    df.loc[outlier_idx, 'CashbackAmount'] = np.random.uniform(1000, 5000, size=50)

    # Generate target variable (Churn)
    # Higher churn probability if Complain == 1, Tenure is low, SatisfactionScore is low
    churn_prob = np.zeros(n_samples)
    churn_prob += np.where(df['Complain'] == 1, 0.3, 0.0)
    churn_prob += np.where(df['Tenure'] < 5, 0.2, 0.0)
    churn_prob += np.where(df['SatisfactionScore'] <= 2, 0.2, 0.0)
    churn_prob += np.where(df['CityTier'] == 3, 0.1, 0.0)
    churn_prob = np.clip(churn_prob, 0, 1)
    
    df['Churn'] = np.random.binomial(1, churn_prob)
    
    return df

if __name__ == "__main__":
    df = generate_ecommerce_data(5000)
    df.to_csv("data/raw_data.csv", index=False)
    print("Generated 5000 synthetic records in data/raw_data.csv")
