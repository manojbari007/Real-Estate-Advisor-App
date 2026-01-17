# Real Estate Investment Advisor: Predicting Property Profitability & Future Value

## Project Overview
Develop a machine learning application to assist potential investors in making real estate decisions. The system classifies whether a property is a "Good Investment" and predicts the estimated property price after 5 years.

## Problem Statement
- **Classification**: Classify whether a property is a "Good Investment".
- **Regression**: Predict the estimated property price after 5 years.
- **Application**: Deploy a user-interactive application using Streamlit.
- **Tracking**: Use MLflow for experiment tracking.

## Business Use Cases
- Empower real estate investors with intelligent tools.
- Support buyers in choosing high-return properties.
- Automate investment analysis for listings.
- Improve customer trust with data-backed predictions.

## Approach
1.  **Data Preprocessing**: Handle missing values, scale features, encode categorical variables, feature engineering.
2.  **EDA**: Analyze price trends, correlations, and feature relationships.
3.  **Model Development**:
    -   **Classification**: Logistic Regression, Random Forest, XGBoost.
    -   **Regression**: Linear Regression, Random Forest, XGBoost.
4.  **MLflow Integration**: Track experiments, log parameters and metrics.
5.  **Streamlit App**: User interface for predictions and insights.

## Dataset
-   **Source**: `dataset/india_housing_prices.csv`
-   **Features**: Location, Property Type, BHK, Size, Price, Amenities, etc.

## Evaluation Metrics
-   **Classification**: Accuracy, Precision, Recall, ROC AUC.
-   **Regression**: RMSE, MAE, R².

## Technologies
-   Python, Pandas, Scikit-learn, XGBoost
-   Streamlit
-   MLflow
-   Matplotlib, Seaborn

## How to Run
1.  Install dependencies: `pip install -r requirements.txt`
2.  Run the training script: `python train.py`
3.  Run the Streamlit app: `streamlit run app.py`
