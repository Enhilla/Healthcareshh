import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import (
    accuracy_score, roc_auc_score, classification_report, confusion_matrix
)

CANDIDATES = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "SVM": SVC(probability=True, random_state=42),
    "KNN": KNeighborsClassifier(),
}

PARAM_GRIDS = {
    "Logistic Regression": {"C": [0.01, 0.1, 1, 10], "solver": ["lbfgs", "liblinear"]},
    "Random Forest": {"n_estimators": [100, 200], "max_depth": [None, 5, 10]},
    "Gradient Boosting": {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1]},
    "SVM": {"C": [0.1, 1, 10], "kernel": ["rbf", "linear"]},
    "KNN": {"n_neighbors": [3, 5, 7, 11]},
}


def compare_models(X_train, y_train, cv: int = 5) -> dict:
    results = {}
    for name, model in CANDIDATES.items():
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
        results[name] = {"mean": scores.mean(), "std": scores.std(), "scores": scores}
        print(f"  {name}: AUC {scores.mean():.3f} ± {scores.std():.3f}")
    return results


def tune_best(name: str, X_train, y_train, cv: int = 5):
    model = CANDIDATES[name]
    grid = GridSearchCV(model, PARAM_GRIDS[name], cv=cv, scoring="roc_auc", n_jobs=-1)
    grid.fit(X_train, y_train)
    print(f"  Best params for {name}: {grid.best_params_}")
    print(f"  Best CV AUC: {grid.best_score_:.3f}")
    return grid.best_estimator_


def evaluate(model, X_test, y_test, feature_names: list | None = None) -> dict:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print(f"\n  Test Accuracy : {acc:.3f}")
    print(f"  Test AUC      : {auc:.3f}")
    print(f"\n{report}")

    importances = None
    if hasattr(model, "feature_importances_") and feature_names:
        importances = dict(zip(feature_names, model.feature_importances_))
    elif hasattr(model, "coef_") and feature_names:
        importances = dict(zip(feature_names, np.abs(model.coef_[0])))

    return {
        "accuracy": acc,
        "auc": auc,
        "confusion_matrix": cm,
        "report": report,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "feature_importances": importances,
    }


def save_model(model, scaler, feature_names: list, path: str = "diabetes_model.pkl"):
    joblib.dump({"model": model, "scaler": scaler, "feature_names": feature_names}, path)
    print(f"  Model saved to {path}")


def train(X_train, X_test, y_train, y_test, feature_names: list, save_path: str = "diabetes_model.pkl"):
    print("\n[1/3] Cross-validating candidates...")
    cv_results = compare_models(X_train, y_train)

    best_name = max(cv_results, key=lambda k: cv_results[k]["mean"])
    print(f"\n  Winner: {best_name} (AUC {cv_results[best_name]['mean']:.3f})")

    print(f"\n[2/3] Tuning {best_name}...")
    best_model = tune_best(best_name, X_train, y_train)

    print("\n[3/3] Evaluating on test set...")
    metrics = evaluate(best_model, X_test, y_test, feature_names)

    return best_model, best_name, cv_results, metrics
