# Customer Liquidity Stress Prediction Using Machine Learning

## Project Overview

This project focuses on developing a machine learning classification model to predict whether a customer is likely to experience **liquidity stress within the next 30 days**.

Liquidity stress occurs when customers experience difficulty meeting their financial obligations due to insufficient available funds.

Using historical customer demographics, account balances, deposits, withdrawals, and transaction activities, this project builds predictive models to identify customers who may be at risk of future liquidity stress.

The primary objective is to help financial institutions identify potentially vulnerable customers early and make more informed, proactive financial decisions.

## Problem Statement

Financial institutions need effective ways to identify customers who may experience liquidity difficulties before the situation occurs.

This project addresses that challenge by developing a binary classification model that predicts:

- `0` – No liquidity stress.
- `1` – Liquidity stress.

The target variable is:

`liquidity_stress_next_30d`

## Dataset Description

The training dataset contains **40,000 customer records and 184 columns**, including the target variable.

The features cover the following categories:

| Feature Category | Description |
|---|---|
| Customer Demographics | Age, gender, region |
| Customer Profile | Smartphone ownership, customer segment, earning pattern |
| Activity | 90-day customer activity rate |
| Transactions | Paybill, deposits, received funds and transfers |
| Withdrawals | Withdrawal frequency, total values and highest withdrawal amounts |
| Account Balances | Monthly average daily account balances across six months |

The dataset contains both numerical and categorical variables.

The target distribution is imbalanced:
- 85% – No liquidity stress.
- 15% – Liquidity stress.

## Tools and Technologies

The project was implemented using Python and the following libraries:

- **Pandas:** Data manipulation and analysis.
- **NumPy:** Numerical computations.
- **Matplotlib:** Data visualization.
- **Seaborn:** Statistical visualization.
- **Scikit-learn:** Data preprocessing, model training and evaluation.
- **XGBoost:** Gradient boosting classification.
- **CatBoost:** Gradient boosting with native categorical feature handling.
- **SHAP:** Model interpretability and feature impact analysis.

## Project Workflow

### 1. Data Preparation and Cleaning

The datasets were examined to understand their structure and quality.

Key preparation activities included:
- Checking dataset dimensions and data types.
- Identifying numerical and categorical variables.
- Checking missing values.
- Checking duplicate records.
- Separating independent variables from the target variable.
- Excluding the customer ID from model training.

### 2. Exploratory Data Analysis (EDA)

Exploratory analysis was conducted to understand the dataset, target distribution and customer financial behaviour.

Particular attention was given to:
- Class imbalance.
- Customer demographics.
- Transaction patterns.
- Monthly account balances.
- Deposit and withdrawal behaviour.

### 3. Data Preprocessing

A preprocessing pipeline was developed to prepare the data for machine learning.

Numerical features:
- Median imputation.
- Standard scaling.

Categorical features:
- Most-frequent-value imputation.
- One-hot encoding for models requiring numerical inputs.

CatBoost was trained using its native categorical feature handling.

The data was divided into training and validation sets using an 80:20 split, with stratification to preserve the target distribution.

### 4. Model Development

Four classification algorithms were trained and evaluated:

1. Logistic Regression
2. Random Forest
3. XGBoost
4. CatBoost

Class imbalance was considered during model development.

### 5. Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- PR-AUC

PR-AUC and recall received particular attention because identifying customers experiencing liquidity stress was an important project objective.

#### Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 68.98% | 28.37% | 70.08% | 40.39% | 75.32% | 35.53% |
| Random Forest | 87.31% | 70.24% | 26.75% | 38.74% | 80.40% | 51.17% |
| XGBoost | 84.26% | 48.21% | 66.08% | 55.75% | 86.56% | 58.82% |
| CatBoost | 84.36% | 48.43% | 65.33% | 55.62% | 86.64% | 59.45% |

**Model Selection: CatBoost**

CatBoost was selected as the preferred model because it achieved the highest PR-AUC (59.45%) among the four models while maintaining competitive precision, recall and F1-score.

Random Forest achieved the highest accuracy and precision, but its recall was considerably lower, meaning it missed many actual liquidity stress cases.

### 6. Confusion Matrix Analysis

The CatBoost confusion matrix at the default classification threshold of 0.5 produced the following results:

| Actual / Predicted | No Stress | Liquidity Stress |
|---|---:|---:|
| No Stress | 5,965 | 835 |
| Liquidity Stress | 416 | 784 |

This showed that the model correctly identified 784 out of 1,200 customers who experienced liquidity stress, while missing 416 cases.

### 7. Classification Threshold Tuning

The default classification threshold of 0.5 was adjusted to investigate the trade-off between precision and recall.

| Threshold | Precision | Recall | F1 Score | False Negatives | False Positives |
|---|---:|---:|---:|---:|---:|
| 0.5 | 48% | 65% | 56% | 416 | 835 |
| 0.4 | 40% | 75% | 52% | 305 | 1,330 |
| 0.3 | 34% | 85% | 48% | 186 | 1,989 |
| 0.2 | 28% | 92% | 42% | 95 | 2,904 |

A threshold of **0.4** was selected as the preferred configuration, increasing recall to approximately 74.58% while avoiding the substantially higher number of false positives produced by lower thresholds.

### 8. Feature Importance Analysis

CatBoost feature importance was used to identify the variables contributing most to the model's predictions.

The top features included:

| Feature | Importance |
|---|---:|
| m6_daily_avg_bal | 5.589 |
| m4_daily_avg_bal | 5.201 |
| m2_daily_avg_bal | 5.133 |
| m1_daily_avg_bal | 4.949 |
| m3_daily_avg_bal | 4.879 |
| m5_daily_avg_bal | 4.771 |
| m2_deposit_total_value | 3.199 |
| m1_deposit_total_value | 3.193 |
| m3_deposit_total_value | 3.021 |

The analysis revealed that monthly average daily account balances were particularly influential in predicting liquidity stress.

Deposit values, received transaction values, customer activity rates and withdrawal patterns also contributed to the predictions.

### 9. Model Interpretability Using SHAP

SHAP (SHapley Additive exPlanations) was used to understand how individual features influenced the model's predictions.

The analysis provided insights into:
- How account balance values influence predicted liquidity stress.
- How deposit values contribute to predictions.
- The influence of incoming transaction values.
- The relative contributions of customer activity and withdrawal behaviour.

The SHAP analysis highlighted the importance of historical account balances and incoming financial activity.

These relationships represent model behaviour and should not be interpreted as proof of causation.

### 10. Test Predictions

After selecting CatBoost and the 0.4 classification threshold, the model was applied to the separate test dataset.

Prediction probabilities were converted into binary classifications:

- Probability >= 0.4: Liquidity stress (1).
- Probability < 0.4: No liquidity stress (0).

The final predictions were combined with customer IDs and exported as a CSV file.

**Output file:** `catboost_liquidity_predictions.csv`

Since the actual target labels for the test dataset were unavailable, test accuracy could not be calculated.

## Key Project Findings

1. Monthly average daily account balances were the strongest group of predictors.
2. Deposit values and received transaction values also contributed significantly to the model's predictions.
3. Random Forest achieved the highest accuracy but had considerably lower recall.
4. CatBoost achieved the highest PR-AUC among the evaluated models.
5. Threshold tuning improved the model's ability to identify customers experiencing liquidity stress.
6. SHAP provided additional insight into how financial behaviour influenced model predictions.

## Conclusion

This project demonstrates how machine learning can be applied to financial customer data to predict potential liquidity stress.

Four classification algorithms were developed and compared, with CatBoost selected as the preferred model based on its precision-recall performance.

Feature importance and SHAP analyses highlighted historical account balances and deposit activity as important predictive signals.

The final model was applied to the test dataset using a classification threshold of 0.4 to generate customer-level liquidity stress predictions.

Overall, the project demonstrates an end-to-end machine learning workflow, covering data preparation, exploratory analysis, model development, evaluation, interpretability and prediction.

## Project Structure

customer-liquidity-stress-prediction/
│
├── notebooks/
│   └── liquidity_stress_prediction.ipynb
│
├── outputs/
│   ├── model_comparison.png
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   └── shap_summary.png
│
├── README.md
└── requirements.txt

## Future Improvements

Potential areas for further development include:
- Hyperparameter optimization.
- Probability calibration.
- Further investigation of temporal data leakage.
- Cost-sensitive threshold optimization.
- Deployment through an API or interactive dashboard.

## Author

**Emmanuel Adeyemi**

Aspiring Data Scientist | Python | Machine Learning | Data Analysis

Interested in using data science and machine learning to solve practical business problems.
