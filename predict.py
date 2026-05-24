"""
Inference interface — CLI or importable module.

CLI usage:
    python predict.py --Pregnancies 2 --Glucose 148 --BloodPressure 72 \
        --SkinThickness 35 --Insulin 0 --BMI 33.6 --DiabetesPedigreeFunction 0.627 --Age 50
"""

import argparse
import joblib
import numpy as np
import pandas as pd

MODEL_PATH = "diabetes_model.pkl"

RISK_LEVELS = {
    (0.0, 0.3): ("Low", "Your risk appears low. Maintain a healthy lifestyle."),
    (0.3, 0.6): ("Moderate", "Moderate risk detected. Consider dietary changes and exercise."),
    (0.6, 1.01): ("High", "High risk detected. Please consult a healthcare professional."),
}

BASE_FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]


def _risk_label(prob: float) -> tuple[str, str]:
    for (lo, hi), (label, advice) in RISK_LEVELS.items():
        if lo <= prob < hi:
            return label, advice
    return "High", RISK_LEVELS[(0.6, 1.01)][1]


def _engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Replace biologically impossible zeros with column medians
    for col in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
        if col in df.columns and (df[col] == 0).any():
            df[col] = df[col].replace(0, df[col].median() if df[col].median() != 0 else 1)
    df["Glucose_BMI"] = df["Glucose"] * df["BMI"]
    df["Age_Pedigree"] = df["Age"] * df["DiabetesPedigreeFunction"]
    df["Glucose_Insulin_Ratio"] = df["Glucose"] / df["Insulin"].replace(0, 1)
    return df


def predict(patient: dict, model_path: str = MODEL_PATH) -> dict:
    """
    patient: dict with keys matching BASE_FEATURES.
    Returns dict with prediction, probability, risk_level, and advice.
    """
    bundle = joblib.load(model_path)
    model = bundle["model"]
    scaler = bundle["scaler"]
    feature_names = bundle["feature_names"]

    df = pd.DataFrame([patient])
    df = _engineer(df)
    df = df[feature_names]

    X_scaled = scaler.transform(df)
    prob = model.predict_proba(X_scaled)[0, 1]
    prediction = int(prob >= 0.5)
    risk, advice = _risk_label(prob)

    return {
        "prediction": prediction,
        "label": "Diabetes" if prediction else "No Diabetes",
        "probability": round(float(prob), 4),
        "risk_level": risk,
        "advice": advice,
    }


def _parse_args():
    parser = argparse.ArgumentParser(description="Diabetes risk prediction")
    for feat in BASE_FEATURES:
        parser.add_argument(f"--{feat}", type=float, required=True)
    parser.add_argument("--model", default=MODEL_PATH)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    patient = {f: getattr(args, f) for f in BASE_FEATURES}
    result = predict(patient, model_path=args.model)

    print(f"\nResult        : {result['label']}")
    print(f"Probability   : {result['probability']:.1%}")
    print(f"Risk Level    : {result['risk_level']}")
    print(f"Advice        : {result['advice']}")
