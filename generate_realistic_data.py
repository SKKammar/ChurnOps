import pandas as pd
import numpy as np

np.random.seed(42)
n_samples = 5000

data = {
    "CustomerID": range(1, n_samples + 1),
    "Tenure": np.random.exponential(scale=12, size=n_samples).astype(int),
    "PreferredLoginDevice": np.random.choice(["Mobile Phone", "Computer", "Phone"], n_samples, p=[0.7, 0.2, 0.1]),
    "CityTier": np.random.choice([1, 2, 3], n_samples, p=[0.5, 0.3, 0.2]),
    "WarehouseToHome": np.random.normal(loc=15, scale=5, size=n_samples).clip(min=5, max=35).astype(int),
    "PreferredPaymentMode": np.random.choice(["Debit Card", "UPI", "Credit Card", "Cash on Delivery", "E wallet"], n_samples),
    "Gender": np.random.choice(["Male", "Female"], n_samples),
    "HourSpendOnApp": np.random.normal(loc=2.5, scale=0.5, size=n_samples).clip(min=0, max=5).round(1),
    "NumberOfDeviceRegistered": np.random.choice([3, 4, 5, 6], n_samples),
    "PreferedOrderCat": np.random.choice(["Laptop & Accessory", "Mobile", "Mobile Phone", "Fashion", "Grocery", "Others"], n_samples),
    "SatisfactionScore": np.random.choice([1, 2, 3, 4, 5], n_samples, p=[0.1, 0.15, 0.4, 0.2, 0.15]),
    "MaritalStatus": np.random.choice(["Single", "Married", "Divorced"], n_samples),
    "NumberOfAddress": np.random.choice([1, 2, 3, 4, 5, 6, 7], n_samples),
    "Complain": np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
    "OrderAmountHikeFromlastYear": np.random.normal(loc=15, scale=3, size=n_samples).clip(min=11, max=25).round(1),
    "CouponUsed": np.random.exponential(scale=2, size=n_samples).astype(int).clip(max=15),
    "OrderCount": np.random.exponential(scale=3, size=n_samples).astype(int).clip(min=1, max=15),
    "DaySinceLastOrder": np.random.exponential(scale=5, size=n_samples).astype(int).clip(max=30),
    "CashbackAmount": np.random.normal(loc=150, scale=30, size=n_samples).clip(min=0).round(2),
}

df = pd.DataFrame(data)

# Inject logical correlations to calculate Churn
# Base churn probability
churn_prob = np.full(n_samples, 0.15) 

# Increase churn if they complained
churn_prob += df["Complain"] * 0.25

# Decrease churn if they have high tenure
churn_prob -= (df["Tenure"] / 100)

# Decrease churn if high satisfaction
churn_prob -= ((df["SatisfactionScore"] - 3) * 0.05)

# Increase churn if high days since last order
churn_prob += (df["DaySinceLastOrder"] / 100)

# Decrease churn if high cashback
churn_prob -= (df["CashbackAmount"] / 1000)

# Clip probabilities to [0.01, 0.95]
churn_prob = np.clip(churn_prob, 0.01, 0.95)

# Generate binary churn
df["Churn"] = np.random.binomial(1, churn_prob)

df.to_csv("data/raw_data.csv", index=False)
print("Generated 5000 rows of realistic e-commerce data.")
