# Customer Churn Prediction – Machine Learning Project

## 1. Problem Statement
The objective of this project is to predict whether a telecommunications customer is likely to leave the company. Early identification of potential churners helps businesses take preventive actions and improve customer retention.

## 2. Dataset
- Dataset: Telco Customer Churn
- Total records: 7,043
- Target variable: Churn (Yes/No)
- Training records: 5,634
- Testing records: 1,409
- Customer ID was removed, and missing values were handled during preprocessing.

## 3. Methodology
The project included:
- Exploratory Data Analysis (EDA) with visualizations.
- Feature engineering, including tenure groups, spending per month, total services, and contract indicators.
- Data preprocessing using Pipeline and ColumnTransformer.
- Training Logistic Regression, Random Forest, and XGBoost classifiers.
- Five-fold Stratified Cross-Validation.
- Hyperparameter tuning using RandomizedSearchCV.
- Class imbalance handling using XGBoost's scale_pos_weight.
- Selection of a classification threshold of 0.48 to achieve the business recall target of at least 75%.

## 4. Model Comparison

| Model | CV ROC-AUC | CV F1 |
|---|---:|---:|
| Logistic Regression | 0.8461 | 0.5938 |
| Random Forest | 0.8274 | 0.6140 |
| XGBoost | 0.8420 | 0.6343 |

Tuned XGBoost was selected because it achieved the highest F1 score and met the business recall requirement.

## 5. Final Test Results

Selected Model: Tuned XGBoost  
Classification Threshold: 0.48

- Accuracy: 75.23%
- Precision: 52.28%
- Recall: 76.74%
- F1 Score: 62.19%
- ROC-AUC: 0.8400

Confusion Matrix:

| | Predicted No Churn | Predicted Churn |
|---|---:|---:|
| Actual No Churn | 773 | 262 |
| Actual Churn | 87 | 287 |

The model correctly identified 287 out of 374 actual churners.

## 6. Important Features
The most influential features included:
1. Month-to-month contract
2. Month-to-month contract indicator
3. Fiber optic internet service
4. No online security
5. Online backup service status

## 7. Limitations
- The model produces some false-positive predictions.
- Feature importance indicates predictive contribution, not causation.
- Model performance may change when applied to new customer populations.
- The selected threshold reflects a recall-focused business objective.

## 8. Business Recommendations
- Identify customers with high predicted churn probability.
- Offer suitable retention plans and contract options.
- Improve online security and technical support services.
- Monitor customer satisfaction and periodically retrain the model.

## 9. Conclusion
The Tuned XGBoost model achieved 84% ROC-AUC and 76.74% recall on the held-out test dataset. It can help telecommunications businesses identify potential churners and prioritize customer retention activities.

**Technology Used:** Python, Pandas, NumPy, Matplotlib, Scikit-learn, XGBoost, Joblib and Jupyter Notebook.