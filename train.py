import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

# Load Dataset
df = pd.read_csv("laptop_data.csv")
print("Dataset Loaded Successfully")
print(df.head())

# Remove Unnecessary Column
if "Unnamed: 0" in df.columns:
    df.drop(columns=["Unnamed: 0"], inplace=True)

# Remove Duplicate Rows
df.drop_duplicates(inplace=True)

# Handle Missing Values
df.dropna(inplace=True)

# Target Column
target = "Price"

# Feature & Target Split
X = df.drop(columns=[target])
y = df[target]

# Numerical & Categorical Columns
numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()
categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()
print(numerical_features)
print(categorical_features)

# Numerical Pipeline
numerical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)

# Categorical Pipeline
categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

# Combine Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)
# Build Model
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

# Create Pipeline
pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ]
)

# Train Model
print("\nTraining Model...")
pipeline.fit(X_train, y_train)
print("Model Trained Successfully!")

# Predict
y_pred = pipeline.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
print("\nModel Performance")
print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R2 Score : {r2:.4f}")

# Feature Importance
feature_names = pipeline.named_steps[
    "preprocessor"
].get_feature_names_out()

importance = pipeline.named_steps[
    "model"
].feature_importances_
feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})
feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)
print("\nTop 10 Important Features")
print(feature_importance.head(10))

# Save Model
joblib.dump(
    pipeline,
    "laptop_price_model.joblib"
)
print("\nModel Saved Successfully!")

# Save Feature Importance
feature_importance.to_csv(
    "feature_importance.csv",
    index=False
)
print("Feature Importance Saved Successfully!")

# Sample Prediction
sample = X_test.iloc[[0]]
actual_price = y_test.iloc[0]
predicted_price = pipeline.predict(sample)[0]
print("\nSample Prediction")
print(f"Actual Price    : {actual_price:.2f}")
print(f"Predicted Price : {predicted_price:.2f}")

# Finished
print("\nTraining Completed Successfully!")