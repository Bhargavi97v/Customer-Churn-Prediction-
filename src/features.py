
from __future__ import annotations

from typing import List, Tuple
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer


TARGET_COL = "Churn"
ID_COL = "customerID"

# Split the dataframe into features and target
def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    X = df.drop(columns=[TARGET_COL, ID_COL])
    y = df[TARGET_COL].map({"Yes": 1, "No": 0})
    return X, y

# Build a preprocessing pipeline for numerical and categorical features
def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features: List[str] = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features: List[str] = X.select_dtypes(include=["object"]).columns.tolist()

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
    # Combine pipelines into a ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )

    return preprocessor

# Create train, validation, and test splits
def make_train_val_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    random_state: int = 42,
):
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        stratify=y,
        random_state=random_state,
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=random_state,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test
