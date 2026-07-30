import shap
import pandas as pd

class ModelExplainer:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.explainer = None
        
    def explain(self, input_df: pd.DataFrame):
        """Returns SHAP values for the input dataframe."""
        # Note: True robust SHAP integration with complex sklearn pipelines 
        # requires TreeExplainer on the underlying model and transformed data.
        try:
            # Get the preprocessor and the xgboost model
            preprocessor = self.pipeline.named_steps['preprocessor']
            model = self.pipeline.named_steps['classifier']
            
            # Transform data
            X_trans = preprocessor.transform(input_df)
            
            # Initialize explainer if not done
            if self.explainer is None:
                self.explainer = shap.TreeExplainer(model)
                
            shap_values = self.explainer.shap_values(X_trans)
            
            # Reconstruct feature names (approximate, since OneHotEncoder expands them)
            try:
                feature_names = preprocessor.get_feature_names_out()
            except:
                feature_names = [f"Feature_{i}" for i in range(X_trans.shape[1])]
            
            import numpy as np
            shap_abs = np.abs(shap_values[0])
            top_indices = np.argsort(shap_abs)[::-1][:3] # Top 3 features
            
            return {
                feature_names[i]: float(shap_values[0][i])
                for i in top_indices
            }
            
        except Exception as e:
            return {"error_explaining": str(e)}
