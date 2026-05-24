import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ZERO_IMPUTE_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

DATASET_URL = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"


def load_data(path: str | None = None) -> pd.DataFrame:
    if path:
        df = pd.read_csv(path)
    else:
        df = pd.read_csv(DATASET_URL)
    return df


def impute_zeros(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ZERO_IMPUTE_COLS:
        median = df.loc[df[col] != 0, col].median()
        df[col] = df[col].replace(0, median)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Glucose_BMI"] = df["Glucose"] * df["BMI"]
    df["Age_Pedigree"] = df["Age"] * df["DiabetesPedigreeFunction"]
    df["Glucose_Insulin_Ratio"] = df["Glucose"] / df["Insulin"]
    return df


def preprocess(path: str | None = None):
    df = load_data(path)
    df = impute_zeros(df)
    df = engineer_features(df)

    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    feature_names = list(X.columns)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names, df
