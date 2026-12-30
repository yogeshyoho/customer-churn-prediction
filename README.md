@"
# Customer Churn Prediction using Machine Learning

## Project Overview
This project predicts whether a telecom customer is likely to leave the company using machine learning classification algorithms.

## Dataset
- Dataset: Telco Customer Churn
- Total records: 7,043
- Target column: Churn
- Yes = 1, No = 0

## Technologies Used
- Python
- Pandas and NumPy
- Matplotlib
- Scikit-learn
- XGBoost
- Joblib
- Jupyter Notebook

## Machine Learning Models
1. Logistic Regression
2. Random Forest
3. XGBoost

## Model Comparison

| Model | ROC-AUC | F1-score |
|---|---:|---:|
| Logistic Regression | 0.8461 | 0.5938 |
| Random Forest | 0.8274 | 0.6140 |
| XGBoost | 0.8420 | 0.6343 |

## Final Model Results
Selected Model: Tuned XGBoost

Decision Threshold: 0.48

| Metric | Result |
|---|---:|
| Accuracy | 75.23% |
| Precision | 52.28% |
| Recall | 76.74% |
| F1-score | 62.19% |
| ROC-AUC | 0.84 |

## Confusion Matrix

| | Predicted No | Predicted Yes |
|---|---:|---:|
| Actual No | 773 | 262 |
| Actual Yes | 87 | 287 |

## Project Structure

- data/ - Original dataset
- new_data/ - New customer sample data
- notebooks/ - Machine learning notebook
- reports/ - Exploratory data analysis charts
- results/ - Model files, evaluation metrics and charts
- predict_new.py - Predict churn for new customers
- predictions.csv - Prediction results
- Customer_Churn_Report.md - Project report

## How to Run

Install the required packages:

```bash
pip install pandas numpy matplotlib scikit-learn xgboost joblib jupyter