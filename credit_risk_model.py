import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold
import shap

class CreditRiskModel:
    def __init__(self):
        self.model = None
        self.feature_engineering_steps = []
        self.explainer = None
    
    def engineer_features(self, df):
        df_copy = df.copy()
        
        # Age-based features
        df_copy['age_group'] = pd.cut(df_copy['age'], bins=[0, 30, 40, 50, 100])
        
        # Income-based features
        df_copy['income_to_debt_ratio'] = df_copy['income'] / (df_copy['debt'] + 1)
        df_copy['credit_utilization'] = df_copy['balance'] / (df_copy['credit_limit'] + 1)
        
        # Credit history
        df_copy['years_credit_history'] = df_copy['account_age_years']
        df_copy['credit_score_normalized'] = (df_copy['credit_score'] - 300) / (850 - 300)
        
        # Behavioral
        df_copy['payment_to_income'] = df_copy['monthly_payment'] / (df_copy['income']/12 + 1)
        df_copy['default_risk_score'] = (
            df_copy['credit_score_normalized'] * -1 +
            df_copy['payment_to_income'] * 0.5 +
            df_copy['credit_utilization'] * 0.3
        )
        
        return df_copy
    
    def train(self, X_train, y_train):
        self.model = XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0
        )
        self.model.fit(X_train, y_train)
    
    def explain(self, X_test):
        self.explainer = shap.TreeExplainer(self.model)
        shap_values = self.explainer.shap_values(X_test)
        return shap_values
    
    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, 1]
    
    def validate(self, X, y, n_folds=5):
        skf = StratifiedKFold(n_splits=n_folds)
        scores = []
        
        for train_idx, test_idx in skf.split(X, y):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            self.train(X_train, y_train)
            score = self.model.score(X_test, y_test)
            scores.append(score)
        
        return np.mean(scores), np.std(scores)

# Usage
if __name__ == "__main__":
    model = CreditRiskModel()
    # Load data and train...
    print("Credit Risk Model initialized")
