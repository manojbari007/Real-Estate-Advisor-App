import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier, XGBRegressor
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, mean_squared_error, mean_absolute_error, r2_score
import mlflow
import mlflow.sklearn
import os
import joblib

# Create directories
os.makedirs('models', exist_ok=True)
os.makedirs('images', exist_ok=True)

# 1. Load Data
print("Loading data...")
df = pd.read_csv('dataset/india_housing_prices.csv')

# Sample data for faster training in this demo
if len(df) > 10000:
    df = df.sample(n=10000, random_state=42)
    df.to_csv('dataset/india_housing_prices_sampled.csv', index=False)
    print("Sampled 10,000 rows for training.")
else:
    print("Dataset is already sampled.")

# 2. Data Preprocessing & Feature Engineering
print("Preprocessing data...")

# Handle missing values (simple strategy for now)
# Drop rows with missing target-related base columns if any, fill others
df = df.dropna(subset=['Price_in_Lakhs', 'Size_in_SqFt'])

# Create Price_per_SqFt if not exists (though prompt says it exists, let's ensure)
if 'Price_per_SqFt' not in df.columns:
    df['Price_per_SqFt'] = (df['Price_in_Lakhs'] * 100000) / df['Size_in_SqFt']

# Feature Engineering: Good Investment Label
# Rule: If Price_per_SqFt < Median Price_per_SqFt of the City, then Good Investment (1), else (0)
city_median_price = df.groupby('City')['Price_per_SqFt'].transform('median')
df['Good_Investment'] = (df['Price_per_SqFt'] < city_median_price).astype(int)

# Feature Engineering: Future Price (5 Years)

np.random.seed(42)
growth_rate = np.random.uniform(0.05, 0.10, size=len(df))
df['Future_Price_5Y'] = df['Price_in_Lakhs'] * ((1 + growth_rate) ** 5)

# Drop ID and other non-useful columns for prediction
drop_cols = ['ID', 'Locality'] # Locality might be too high cardinality for this demo
df_model = df.drop(columns=drop_cols, errors='ignore')

# Separate Features and Targets
X = df_model.drop(columns=['Good_Investment', 'Future_Price_5Y', 'Price_per_SqFt']) 
y_class = df_model['Good_Investment']
y_reg = df_model['Future_Price_5Y']

# Identify categorical and numerical columns
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

print(f"Categorical columns: {categorical_cols}")
print(f"Numerical columns: {numerical_cols}")

# Preprocessing Pipeline
numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_cols),
        ('cat', categorical_transformer, categorical_cols)
    ])

# Split Data
X_train, X_test, y_class_train, y_class_test, y_reg_train, y_reg_test = train_test_split(
    X, y_class, y_reg, test_size=0.2, random_state=42
)

# 3. EDA
print("Performing EDA...")
plt.figure(figsize=(10, 6))
sns.histplot(df['Price_in_Lakhs'], bins=30, kde=True)
plt.title('Distribution of Property Prices')
plt.savefig('images/price_distribution.png')

plt.figure(figsize=(10, 6))
sns.scatterplot(x='Size_in_SqFt', y='Price_in_Lakhs', data=df)
plt.title('Size vs Price')
plt.savefig('images/size_vs_price.png')

plt.figure(figsize=(12, 6))
if 'City' in df.columns:
    sns.boxplot(x='City', y='Price_in_Lakhs', data=df)
    plt.xticks(rotation=45)
    plt.title('Price by City')
    plt.savefig('images/price_by_city.png')
    

# 4. Model Training & MLflow Tracking
mlflow.set_experiment("Real_Estate_Advisor")

def train_evaluate_classifier(model, name):
    with mlflow.start_run(run_name=f"Class_{name}"):
        pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                   ('classifier', model)])
        pipeline.fit(X_train, y_class_train)
        y_pred = pipeline.predict(X_test)
        
        acc = accuracy_score(y_class_test, y_pred)
        prec = precision_score(y_class_test, y_pred)
        rec = recall_score(y_class_test, y_pred)
        roc = roc_auc_score(y_class_test, y_pred)
        
        mlflow.log_param("model", name)
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("precision", prec)
        mlflow.log_metric("recall", rec)
        mlflow.log_metric("roc_auc", roc)
        
        print(f"Classifier: {name} - Accuracy: {acc:.4f}, AUC: {roc:.4f}")
        return pipeline, acc

def train_evaluate_regressor(model, name):
    with mlflow.start_run(run_name=f"Reg_{name}"):
        pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                   ('regressor', model)])
        pipeline.fit(X_train, y_reg_train)
        y_pred = pipeline.predict(X_test)
        
        rmse = np.sqrt(mean_squared_error(y_reg_test, y_pred))
        mae = mean_absolute_error(y_reg_test, y_pred)
        r2 = r2_score(y_reg_test, y_pred)
        
        mlflow.log_param("model", name)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)
        
        print(f"Regressor: {name} - RMSE: {rmse:.4f}, R2: {r2:.4f}")
        return pipeline, r2

# Classifiers
clf_models = {
    "LogisticRegression": LogisticRegression(max_iter=1000),
    "RandomForestClassifier": RandomForestClassifier(n_estimators=100, random_state=42),
    "XGBClassifier": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
}

best_clf_name = ""
best_clf_score = 0
best_clf_model = None

print("\nTraining Classifiers...")
for name, model in clf_models.items():
    pipeline, score = train_evaluate_classifier(model, name)
    if score > best_clf_score:
        best_clf_score = score
        best_clf_name = name
        best_clf_model = pipeline

print(f"\nBest Classifier: {best_clf_name} with Accuracy: {best_clf_score:.4f}")
joblib.dump(best_clf_model, 'models/best_classifier.pkl')

# Regressors
reg_models = {
    "LinearRegression": LinearRegression(),
    "RandomForestRegressor": RandomForestRegressor(n_estimators=100, random_state=42),
    "XGBRegressor": XGBRegressor(random_state=42)
}

best_reg_name = ""
best_reg_score = -float('inf')
best_reg_model = None

print("\nTraining Regressors...")
for name, model in reg_models.items():
    pipeline, score = train_evaluate_regressor(model, name)
    if score > best_reg_score:
        best_reg_score = score
        best_reg_name = name
        best_reg_model = pipeline

print(f"\nBest Regressor: {best_reg_name} with R2: {best_reg_score:.4f}")
joblib.dump(best_reg_model, 'models/best_regressor.pkl')

print("\nTraining complete. Models saved.")
