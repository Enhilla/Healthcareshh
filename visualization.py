import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import roc_curve, auc
from sklearn.model_selection import learning_curve

plt.style.use("seaborn-v0_8-whitegrid")
PALETTE = ["#2196F3", "#F44336"]


def plot_eda(df, save_path="plots/eda_overview.png"):
    features = ["Glucose", "BMI", "Age", "Insulin", "BloodPressure", "DiabetesPedigreeFunction"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle("EDA — Feature Distributions by Outcome", fontsize=16, fontweight="bold")

    for ax, feat in zip(axes.flatten(), features):
        for outcome, color in zip([0, 1], PALETTE):
            subset = df[df["Outcome"] == outcome][feat]
            ax.hist(subset, bins=25, alpha=0.6, color=color,
                    label="No Diabetes" if outcome == 0 else "Diabetes")
        ax.set_title(feat)
        ax.legend(fontsize=8)

    plt.tight_layout()
    _save(fig, save_path)


def plot_model_comparison(cv_results: dict, save_path="plots/model_comparison.png"):
    names = list(cv_results.keys())
    means = [cv_results[n]["mean"] for n in names]
    stds = [cv_results[n]["std"] for n in names]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(names, means, xerr=stds, color="#2196F3", alpha=0.8, capsize=5)
    ax.set_xlabel("CV ROC-AUC")
    ax.set_title("5-Fold Cross-Validation Model Comparison", fontweight="bold")
    ax.set_xlim(0.5, 1.0)

    for bar, mean in zip(bars, means):
        ax.text(mean + 0.003, bar.get_y() + bar.get_height() / 2,
                f"{mean:.3f}", va="center", fontsize=10)

    plt.tight_layout()
    _save(fig, save_path)


def plot_roc(model, X_test, y_test, model_name: str, save_path="plots/roc_curve.png"):
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color="#2196F3", lw=2, label=f"{model_name} (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--", label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve", fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()
    _save(fig, save_path)


def plot_confusion_matrix(cm, save_path="plots/confusion_matrix.png"):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["No Diabetes", "Diabetes"],
                yticklabels=["No Diabetes", "Diabetes"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix", fontweight="bold")
    plt.tight_layout()
    _save(fig, save_path)


def plot_feature_importance(importances: dict, save_path="plots/feature_importance.png"):
    sorted_items = sorted(importances.items(), key=lambda x: x[1], reverse=True)
    features, values = zip(*sorted_items)

    fig, ax = plt.subplots(figsize=(9, 6))
    colors = ["#F44336" if i == 0 else "#2196F3" for i in range(len(features))]
    ax.barh(list(reversed(features)), list(reversed(values)), color=list(reversed(colors)))
    ax.set_xlabel("Importance")
    ax.set_title("Feature Importances", fontweight="bold")
    plt.tight_layout()
    _save(fig, save_path)


def plot_learning_curve(model, X_train, y_train, save_path="plots/learning_curve.png"):
    train_sizes, train_scores, val_scores = learning_curve(
        model, X_train, y_train, cv=5, scoring="roc_auc",
        train_sizes=np.linspace(0.1, 1.0, 10), n_jobs=-1
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(train_sizes, train_scores.mean(axis=1), "o-", color="#2196F3", label="Train AUC")
    ax.fill_between(train_sizes,
                    train_scores.mean(1) - train_scores.std(1),
                    train_scores.mean(1) + train_scores.std(1), alpha=0.15, color="#2196F3")
    ax.plot(train_sizes, val_scores.mean(axis=1), "o-", color="#F44336", label="CV AUC")
    ax.fill_between(train_sizes,
                    val_scores.mean(1) - val_scores.std(1),
                    val_scores.mean(1) + val_scores.std(1), alpha=0.15, color="#F44336")
    ax.set_xlabel("Training Samples")
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Learning Curve", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    _save(fig, save_path)


def generate_all(df, model, best_name, cv_results, metrics, X_train, y_train, X_test, y_test):
    import os
    os.makedirs("plots", exist_ok=True)

    print("  Generating EDA overview...")
    plot_eda(df)
    print("  Generating model comparison...")
    plot_model_comparison(cv_results)
    print("  Generating ROC curve...")
    plot_roc(model, X_test, y_test, best_name)
    print("  Generating confusion matrix...")
    plot_confusion_matrix(metrics["confusion_matrix"])
    if metrics.get("feature_importances"):
        print("  Generating feature importance...")
        plot_feature_importance(metrics["feature_importances"])
    print("  Generating learning curve...")
    plot_learning_curve(model, X_train, y_train)
    print("  All plots saved to plots/")


def _save(fig, path: str):
    import os
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
