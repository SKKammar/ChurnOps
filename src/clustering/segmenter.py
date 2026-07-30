import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import joblib
from pathlib import Path

class CustomerSegmenter:
    """K-Means clustering to assign customer segments."""
    def __init__(self, n_clusters=3, model_dir="models"):
        self.n_clusters = n_clusters
        self.model_dir = Path(model_dir)
        self.kmeans = None
        self.scaler = None
        self.load_models()
        
    def load_models(self):
        kmeans_path = self.model_dir / "kmeans.joblib"
        scaler_path = self.model_dir / "kmeans_scaler.joblib"
        if kmeans_path.exists() and scaler_path.exists():
            self.kmeans = joblib.load(kmeans_path)
            self.scaler = joblib.load(scaler_path)
            
    def train(self, df):
        """Train clustering on a few key behavioral features."""
        # Focus on Tenure, CashbackAmount, SatisfactionScore
        features = df[['Tenure', 'CashbackAmount', 'SatisfactionScore']].fillna(0)
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(features)
        
        self.kmeans = KMeans(n_clusters=self.n_clusters, random_state=42)
        self.kmeans.fit(X_scaled)
        
        self.model_dir.mkdir(exist_ok=True)
        joblib.dump(self.kmeans, self.model_dir / "kmeans.joblib")
        joblib.dump(self.scaler, self.model_dir / "kmeans_scaler.joblib")
        
    def predict_segment(self, input_dict):
        """Assigns segment to a new customer."""
        if self.kmeans is None:
            return "Unknown Segment (Model not trained)"
            
        tenure = input_dict.get('Tenure', 0) or 0
        cashback = input_dict.get('CashbackAmount', 0) or 0
        sat = input_dict.get('SatisfactionScore', 3) or 3
        
        X = np.array([[tenure, cashback, sat]])
        X_scaled = self.scaler.transform(X)
        cluster = self.kmeans.predict(X_scaled)[0]
        
        segment_names = {
            0: "High-Value Loyalists (Cluster 0)",
            1: "At-Risk New Customers (Cluster 1)",
            2: "Discount Seekers (Cluster 2)"
        }
        return segment_names.get(cluster, f"Cluster {cluster}")
