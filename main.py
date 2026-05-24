"""
End-to-end diabetes prediction pipeline.
Run: python main.py [--data path/to/diabetes.csv]
"""

import argparse
import os
import sys

MODEL_SAVE_PATH = "diabetes_model.pkl"


def main():
    parser = argparse.ArgumentParser(description="Diabetes Prediction Pipeline")
    parser.add_argument("--data", default=None, help="Path to CSV dataset (optional)")
    parser.add_argument("--no-plots", action="store_true", help="Skip plot generation")
    args = parser.parse_args()

    print("=" * 55)
    print("   Diabetes Prediction Pipeline")
    print("=" * 55)

    # --- Preprocessing ---
    print("\n[Step 1] Loading and preprocessing data...")
    from data_preprocessing import preprocess
    X_train, X_test, y_train, y_test, scaler, feature_names, df = preprocess(args.data)
    print(f"  Dataset shape  : {df.shape}")
    print(f"  Train / Test   : {len(y_train)} / {len(y_test)}")
    print(f"  Outcome balance: {y_train.mean():.1%} positive (train)")

    # --- Training ---
    print("\n[Step 2] Training models...")
    from model_training import train, save_model
    model, best_name, cv_results, metrics = train(
        X_train, X_test, y_train, y_test, feature_names
    )

    # --- Save model ---
    print("\n[Step 3] Saving model...")
    save_model(model, scaler, feature_names, MODEL_SAVE_PATH)

    # --- Visualizations ---
    if not args.no_plots:
        print("\n[Step 4] Generating visualizations...")
        from visualization import generate_all
        generate_all(df, model, best_name, cv_results, metrics,
                     X_train, y_train, X_test, y_test)

    # --- Demo prediction ---
    print("\n[Step 5] Demo prediction (sample patient)...")
    from predict import predict
    sample = {
        "Pregnancies": 2,
        "Glucose": 148,
        "BloodPressure": 72,
        "SkinThickness": 35,
        "Insulin": 0,
        "BMI": 33.6,
        "DiabetesPedigreeFunction": 0.627,
        "Age": 50,
    }
    result = predict(sample, model_path=MODEL_SAVE_PATH)
    print(f"  Result      : {result['label']}")
    print(f"  Probability : {result['probability']:.1%}")
    print(f"  Risk Level  : {result['risk_level']}")
    print(f"  Advice      : {result['advice']}")

    print("\n" + "=" * 55)
    print("   Pipeline complete.")
    print(f"   Model : {MODEL_SAVE_PATH}")
    if not args.no_plots:
        print("   Plots : plots/")
    print("=" * 55)


if __name__ == "__main__":
    main()
