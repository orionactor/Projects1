"""
Beginner-friendly end-to-end Machine Learning project:
House Price Prediction with Linear Regression.

What you will learn:
1) How to load and inspect data
2) How to split data into train/test sets
3) How to create a preprocessing + model pipeline
4) How to train and evaluate a model
5) How to save and reuse a trained model

Run:
    python beginner_ml_project.py
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# -----------------------------
# STEP 1: Create or load data
# -----------------------------
# For beginners, we create a small dataset inside code.
# In real projects, you would read CSV:
# df = pd.read_csv("your_file.csv")

def build_sample_dataset() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 300

    size_sqft = rng.normal(1500, 400, n).clip(400, 4000)
    bedrooms = rng.integers(1, 6, n)
    age_years = rng.integers(0, 40, n)
    neighborhood = rng.choice(["A", "B", "C"], n, p=[0.4, 0.35, 0.25])

    # Synthetic target formula + noise
    neighborhood_bonus = {"A": 50000, "B": 20000, "C": -5000}
    base_price = (
        50000
        + size_sqft * 180
        + bedrooms * 15000
        - age_years * 1200
        + np.vectorize(neighborhood_bonus.get)(neighborhood)
    )
    noise = rng.normal(0, 30000, n)
    price = base_price + noise

    df = pd.DataFrame(
        {
            "size_sqft": size_sqft,
            "bedrooms": bedrooms,
            "age_years": age_years,
            "neighborhood": neighborhood,
            "price": price,
        }
    )

    # Add a few missing values to simulate real-world messy data
    missing_idx = rng.choice(df.index, size=15, replace=False)
    df.loc[missing_idx, "size_sqft"] = np.nan
    return df


# -----------------------------
# STEP 2: Split features/target
# -----------------------------
def split_features_target(df: pd.DataFrame):
    X = df.drop(columns=["price"])
    y = df["price"]
    return X, y


# -----------------------------
# STEP 3: Build preprocessing
# -----------------------------
def build_preprocessor() -> ColumnTransformer:
    numeric_features = ["size_sqft", "bedrooms", "age_years"]
    categorical_features = ["neighborhood"]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )


# -----------------------------
# STEP 4: Train model
# -----------------------------
def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    preprocessor = build_preprocessor()
    model = LinearRegression()

    # One pipeline = preprocessing + model
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    pipeline.fit(X_train, y_train)
    return pipeline


# -----------------------------
# STEP 5: Evaluate model
# -----------------------------
def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> None:
    preds = model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    print("\nModel Evaluation:")
    print(f"MAE:  {mae:,.2f}")
    print(f"RMSE: {rmse:,.2f}")
    print(f"R²:   {r2:.4f}")


# -----------------------------
# STEP 6: Save and reload model
# -----------------------------
def save_model(model: Pipeline, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    print(f"\nSaved model to: {path}")


def load_model(path: Path) -> Pipeline:
    return joblib.load(path)


def predict_single_example(model: Pipeline) -> None:
    # Example new input data
    sample = pd.DataFrame(
        [
            {
                "size_sqft": 1800,
                "bedrooms": 3,
                "age_years": 8,
                "neighborhood": "A",
            }
        ]
    )

    predicted_price = model.predict(sample)[0]
    print(f"\nPredicted price for sample house: ${predicted_price:,.2f}")


def main() -> None:
    print("Building beginner ML project: House Price Prediction")

    df = build_sample_dataset()
    print("\nFirst 5 rows:")
    print(df.head())

    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = train_model(X_train, y_train)
    evaluate_model(model, X_test, y_test)

    model_path = Path("artifacts/house_price_model.joblib")
    save_model(model, model_path)

    loaded_model = load_model(model_path)
    predict_single_example(loaded_model)


if __name__ == "__main__":
    main()
