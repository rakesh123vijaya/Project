import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Machine Learning libraries
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.model_selection import GridSearchCV
import joblib

# Load dataset
df = pd.read_excel("health_insurance_data.xlsx")

print(df.head())
print(df.shape)
print(df.columns)


# Remove extra spaces and convert column names to lowercase
df.columns = df.columns.str.strip().str.lower()

print(df.columns)

# Input features
features = [
    'age',
    'gender',
    'bmi',
    'children',
    'smoker',
    'region'
]

# Target variable
target = 'charges in inr'


# Select required columns
df = df[features + [target]]

# Convert numerical columns to numeric
numeric_columns = ['age', 'bmi', 'children', target]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Remove rows where target charges are missing
df = df.dropna(subset=[target])

# Check missing values
print("Missing values:")
print(df.isnull().sum())

# Check duplicates
print("Duplicate rows:", df.duplicated().sum())

print("Dataset shape:", df.shape)


#Separate input features and target variable
X = df[features]

y = df[target]

print("Input features:")
print(X.head())

print("\nTarget variable:")
print(y.head())


#Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

#Data processing
# Numerical features
numeric_features = ['age', 'bmi', 'children']

# Categorical features
categorical_features = [
    'gender',
    'smoker',
    'region'
]

# Numerical preprocessing
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Categorical preprocessing
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

# Combine preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ]
)

#Train Muliple model
models = {
    'Linear Regression': LinearRegression(),

    'Decision Tree': DecisionTreeRegressor(
        random_state=42
    ),

    'Random Forest': RandomForestRegressor(
        random_state=42
    ),

    'Gradient Boosting': GradientBoostingRegressor(
        random_state=42
    )
}

results = []

trained_models = {}

for name, model in models.items():

    # Create pipeline
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', model)
    ])

    # Train model
    pipeline.fit(X_train, y_train)

    # Predict test data
    y_pred = pipeline.predict(X_test)

    # Evaluation metrics
    mae = mean_absolute_error(y_test, y_pred)

    mse = mean_squared_error(y_test, y_pred)

    rmse = np.sqrt(mse)

    r2 = r2_score(y_test, y_pred)

    # Store results
    results.append({
        'Model': name,
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'R2 Score': r2
    })

    trained_models[name] = pipeline

    print("\nModel:", name)
    print("MAE:", mae)
    print("MSE:", mse)
    print("RMSE:", rmse)
    print("R2 Score:", r2)

#Compare model performance
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by='MAE',
    ascending=True
)

print(results_df)

plt.figure(figsize=(10, 5))

sns.barplot(
    data=results_df,
    x='Model',
    y='MAE'
)

plt.title("Model Comparison - MAE")
plt.xlabel("Machine Learning Model")
plt.ylabel("Mean Absolute Error")

plt.xticks(rotation=20)

plt.show()

rf_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', RandomForestRegressor(
        random_state=42
    ))
])

# Hyperparameter values to test
params = {
    'model__n_estimators': [100, 200],
    'model__max_depth': [5, 10, None],
    'model__min_samples_split': [2, 5],
    'model__min_samples_leaf': [1, 2]
}

grid_search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=params,
    cv=5,
    scoring='neg_mean_absolute_error',
    n_jobs=1
)

# Train and tune
grid_search.fit(X_train, y_train)

print("Best Parameters:")
print(grid_search.best_params_)

print("Best Cross-Validation MAE:")
print(-grid_search.best_score_)

best_model = grid_search.best_estimator_

# Predict test data
y_pred = best_model.predict(X_test)

# Calculate metrics
mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("Tuned Random Forest Results")

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)


#Compare actual and predicted charges
comparison = pd.DataFrame({
    'Actual Charges': y_test.values,
    'Predicted Charges': y_pred
})

print(comparison.head(10))

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    y_pred,
    alpha=0.6
)

plt.title("Actual vs Predicted Insurance Charges")
plt.xlabel("Actual Charges in INR")
plt.ylabel("Predicted Charges in INR")

plt.show()

import joblib

joblib.dump(best_model, "medibuddy_insurance_model.joblib")

print("Model saved successfully")


#Predict insurance charges for a new customer
# Load saved model
model = joblib.load("medibuddy_insurance_model.joblib")

# New customer details
new_customer = pd.DataFrame({
    'age': [35],
    'gender': ['female'],
    'bmi': [27.5],
    'children': [1],
    'smoker': ['no'],
    'region': ['southeast']
})

# Predict charges
prediction = model.predict(new_customer)

print(
    "Predicted Insurance Charges in INR:",
    prediction[0]
)
