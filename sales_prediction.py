import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("Advertising.csv")

# Display first 5 rows
print("First 5 Rows:")
print(df.head())

# Dataset shape
print("\nDataset Shape:")
print(df.shape)

# Column names
print("\nColumn Names:")
print(df.columns)

# Dataset information
print("\nDataset Information:")
df.info()

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Remove unnecessary ID column
df = df.drop(columns=["Unnamed: 0"])

# Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Remove duplicates if present
df = df.drop_duplicates()

# Display cleaned dataset
print("\nCleaned Dataset:")
print(df.head())

# Correlation analysis
print("\nCorrelation Matrix:")
print(df.corr())

# Correlation heatmap
plt.figure(figsize=(8, 6))

sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")

plt.title("Advertising and Sales Correlation")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.show()

# Advertising spend vs Sales
for platform in ["TV", "Radio", "Newspaper"]:

    plt.figure(figsize=(8, 5))

    sns.scatterplot(
        data=df,
        x=platform,
        y="Sales"
    )

    plt.title(f"{platform} Advertising vs Sales")
    plt.xlabel(f"{platform} Advertising Spend")
    plt.ylabel("Sales")

    plt.tight_layout()
    plt.savefig(f"{platform}_vs_Sales.png")
    plt.show()

    # Import machine learning libraries
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error, r2_score

# Select input features and target
X = df[["TV", "Radio", "Newspaper"]]
y = df["Sales"]

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create and train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict sales
y_pred = model.predict(X_test)

print("\nModel Training Completed!")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# Evaluate model
print("\nModel Evaluation:")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2 Score:", r2_score(y_test, y_pred))

# Actual vs Predicted Sales
plt.figure(figsize=(8, 6))

sns.scatterplot(x=y_test, y=y_pred, color="blue")

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red",
    linestyle="--"
)

plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")

plt.tight_layout()
plt.savefig("actual_vs_predicted.png")
plt.show()

# Linear Regression coefficients
importance = pd.DataFrame({
    "Platform": X.columns,
    "Coefficient": model.coef_
})

print("\nFeature Coefficients:")
print(importance)

print("\nIntercept:", model.intercept_)

# Feature coefficient visualization
plt.figure(figsize=(8, 5))

sns.barplot(
    data=importance,
    x="Platform",
    y="Coefficient"
)

plt.title("Advertising Platform Coefficients")
plt.ylabel("Regression Coefficient")

plt.tight_layout()
plt.savefig("feature_coefficients.png")
plt.show()

# Custom sales prediction
new_data = pd.DataFrame({
    "TV": [200],
    "Radio": [30],
    "Newspaper": [40]
})

predicted_sales = model.predict(new_data)

print("\nCustom Sales Prediction:")
print("TV Spend: 200")
print("Radio Spend: 30")
print("Newspaper Spend: 40")

print("Predicted Sales:", round(predicted_sales[0], 2))

# Random Forest Regression
from sklearn.ensemble import RandomForestRegressor

# Create Random Forest model
rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# Train model
rf_model.fit(X_train, y_train)

# Predict sales
rf_pred = rf_model.predict(X_test)

print("\nRandom Forest Training Completed!")

# Model evaluation
print("\nRandom Forest Evaluation:")
print("MAE:", mean_absolute_error(y_test, rf_pred))
print("MSE:", mean_squared_error(y_test, rf_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, rf_pred)))
print("R2 Score:", r2_score(y_test, rf_pred))

# Model Comparison
print("\nModel Comparison:")

comparison = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest"],
    "MAE": [
        mean_absolute_error(y_test, y_pred),
        mean_absolute_error(y_test, rf_pred)
    ],
    "RMSE": [
        np.sqrt(mean_squared_error(y_test, y_pred)),
        np.sqrt(mean_squared_error(y_test, rf_pred))
    ],
    "R2 Score": [
        r2_score(y_test, y_pred),
        r2_score(y_test, rf_pred)
    ]
})

print(comparison)

# Compare R2 scores
plt.figure(figsize=(8, 5))

sns.barplot(
    data=comparison,
    x="Model",
    y="R2 Score"
)

plt.title("Regression Model Comparison")
plt.ylabel("R2 Score")
plt.ylim(0, 1)

plt.tight_layout()
plt.savefig("model_comparison.png")
plt.show()

# Feature Importance

importance = pd.DataFrame({
    "Platform": X.columns,
    "Importance": rf_model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")
print(importance)

plt.figure(figsize=(8, 5))

sns.barplot(
    data=importance,
    x="Platform",
    y="Importance"
)

plt.title("Advertising Feature Importance")
plt.xlabel("Advertising Platform")
plt.ylabel("Importance Score")

plt.savefig("feature_importance.png")
plt.show()

# Save the Best Model

import joblib

joblib.dump(rf_model, "sales_prediction_model.pkl")

print("\nBest model saved successfully!")

# Cross Validation

from sklearn.model_selection import cross_val_score

cv_scores = cross_val_score(
    rf_model,
    X,
    y,
    cv=5,
    scoring="r2"
)

print("\nCross Validation Results:")
print("Individual Scores:", cv_scores)
print("Mean R2 Score:", cv_scores.mean())
print("Standard Deviation:", cv_scores.std())