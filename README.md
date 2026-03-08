# Credit Risk Analysis

Enterprise-grade credit risk modeling with advanced feature engineering and model explainability.

## Overview
Predicting credit default risk using gradient boosting with comprehensive feature engineering. Includes SHAP-based model interpretation for regulatory compliance.

## Features
- 50+ engineered features
- Missing value handling strategies
- Outlier detection & treatment
- WoE (Weight of Evidence) binning
- Correlation analysis

## Models
1. **Logistic Regression** - Baseline & interpretability
2. **Random Forest** - Non-linear patterns
3. **XGBoost** - Production model
4. **LightGBM** - Fast alternative

## Performance
- AUC-ROC: 0.89
- Gini: 0.78
- KS Statistic: 0.65
- Precision @ 5%: 0.42

## Validation
- Stratified 5-fold CV
- Time-based split validation
- Stability testing
- Out-of-sample performance

## Risk Segmentation
- Low Risk (PD < 2%)
- Medium Risk (2-5%)
- High Risk (5-10%)
- Very High Risk (> 10%)

## Regulatory Compliance
- GDPR compliant data handling
- Explainable predictions (SHAP)
- Audit trail logging
- Fair lending checks (disparate impact)
# Additional Documentation

## Installation & Setup
see README
