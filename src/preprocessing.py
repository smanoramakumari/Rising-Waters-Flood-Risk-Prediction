"""
Rising Waters — Data Preprocessing Module
==========================================
Reusable preprocessing pipeline for the flood prediction dataset.
Handles cleaning, encoding, scaling, and train/test splitting.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import joblib
import os


def load_dataset(path):
    """Load the flood prediction CSV dataset."""
    df = pd.read_csv(path)
    print(f"📂 Loaded dataset: {path}")
    print(f"   Shape: {df.shape}")
    return df


def handle_missing_values(df):
    """Impute missing values with column median for numeric columns."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    missing_before = df.isnull().sum().sum()

    for col in numeric_cols:
        if df[col].isnull().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            print(f"   ⚡ Filled {col} missing values with median: {median_val:.2f}")

    missing_after = df.isnull().sum().sum()
    print(f"   ✅ Missing values: {missing_before} → {missing_after}")
    return df


def treat_outliers(df, method="clip"):
    """Detect and treat outliers using the IQR method."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    total_treated = 0

    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        outliers = ((df[col] < lower) | (df[col] > upper)).sum()
        if outliers > 0:
            if method == "clip":
                df[col] = df[col].clip(lower=lower, upper=upper)
            total_treated += outliers

    print(f"   ✅ Outliers treated (IQR {method}): {total_treated} values")
    return df


def encode_target(df, target_col="FLOODS"):
    """Encode the target variable: YES → 1, NO → 0."""
    df[target_col] = df[target_col].map({"YES": 1, "NO": 0})
    print(f"   ✅ Target encoded: YES → 1, NO → 0")
    print(f"      Class distribution: {dict(df[target_col].value_counts())}")
    return df


def split_features_target(df, target_col="FLOODS"):
    """Split the dataset into features (X) and target (y)."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    print(f"   ✅ Features: {list(X.columns)}")
    print(f"      X shape: {X.shape}, y shape: {y.shape}")
    return X, y


def scale_features(X_train, X_test, save_path=None):
    """Apply StandardScaler to features. Optionally save the scaler."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"   ✅ Features scaled with StandardScaler")

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        joblib.dump(scaler, save_path)
        print(f"   💾 Scaler saved: {save_path}")

    return X_train_scaled, X_test_scaled, scaler


def preprocess_pipeline(dataset_path, scaler_save_path=None, test_size=0.2, random_state=42):
    """
    Run the complete preprocessing pipeline.

    Parameters
    ----------
    dataset_path : str
        Path to the floods.csv file.
    scaler_save_path : str, optional
        Path to save the fitted scaler object.
    test_size : float
        Fraction of data for testing.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    X_train, X_test, y_train, y_test, scaler, feature_names
    """
    print("\n" + "=" * 60)
    print("  PREPROCESSING PIPELINE")
    print("=" * 60)

    # 1. Load
    print("\n── Step 1: Load Dataset ──")
    df = load_dataset(dataset_path)

    # 2. Handle missing values
    print("\n── Step 2: Handle Missing Values ──")
    df = handle_missing_values(df)

    # 3. Treat outliers
    print("\n── Step 3: Treat Outliers ──")
    df = treat_outliers(df, method="clip")

    # 4. Encode target
    print("\n── Step 4: Encode Target ──")
    df = encode_target(df)

    # 5. Split features and target
    print("\n── Step 5: Split Features & Target ──")
    X, y = split_features_target(df)
    feature_names = list(X.columns)

    # 6. Train/test split
    print("\n── Step 6: Train/Test Split ──")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"   ✅ Train: {X_train.shape[0]} samples, Test: {X_test.shape[0]} samples")

    # 7. Scale features
    print("\n── Step 7: Feature Scaling ──")
    X_train_scaled, X_test_scaled, scaler = scale_features(
        X_train, X_test, save_path=scaler_save_path
    )

    print("\n" + "=" * 60)
    print("  PREPROCESSING COMPLETE")
    print("=" * 60)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names


if __name__ == "__main__":
    # Run standalone for testing
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_path = os.path.join(base_dir, "data", "floods.csv")
    scaler_path = os.path.join(base_dir, "models", "scaler.pkl")

    X_train, X_test, y_train, y_test, scaler, features = preprocess_pipeline(
        dataset_path, scaler_save_path=scaler_path
    )
