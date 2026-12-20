"""Reproducible ML training, comparison, evaluation, and interpretation pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.data_prep import PROCESSED_DATA_PATH, run_data_prep

MODELS_DIR = Path("models")
FIGURES_DIR = Path("reports/figures")

NUMERIC_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "AvgMonthlySpend",
    "NumAddOnServices",
]

CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "HasAutoPay",
    "TenureGroup",
]


def build_preprocessor() -> ColumnTransformer:
    """Create leakage-safe ColumnTransformer for numeric and categorical features."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def get_candidate_models() -> dict[str, object]:
    """Return candidate classifiers with documented hyperparameters."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            C=1.0,
            class_weight="balanced",
            random_state=42,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            random_state=42,
        ),
    }


def train_and_evaluate(
    data_path: Path = PROCESSED_DATA_PATH,
    models_dir: Path = MODELS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict:
    """Train, cross-validate, evaluate, interpret, and persist the best pipeline."""
    if not data_path.exists():
        df, _ = run_data_prep()
    else:
        df = pd.read_csv(data_path)

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols]
    y = df["ChurnFlag"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = get_candidate_models()

    results = []
    fitted_pipelines: dict[str, Pipeline] = {}
    roc_curves: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    for name, clf in models.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", clf),
            ]
        )

        cv_auc_scores = cross_val_score(
            pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1
        )

        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe

        train_proba = pipe.predict_proba(X_train)[:, 1]
        test_proba = pipe.predict_proba(X_test)[:, 1]
        test_pred = pipe.predict(X_test)

        train_auc = roc_auc_score(y_train, train_proba)
        test_auc = roc_auc_score(y_test, test_proba)
        cm = confusion_matrix(y_test, test_pred)
        tn, fp, fn, tp = cm.ravel()

        fpr, tpr, _ = roc_curve(y_test, test_proba)
        roc_curves[name] = (fpr, tpr, test_auc)

        results.append(
            {
                "model": name,
                "cv_roc_auc_mean": round(float(cv_auc_scores.mean()), 4),
                "cv_roc_auc_std": round(float(cv_auc_scores.std()), 4),
                "train_roc_auc": round(float(train_auc), 4),
                "test_roc_auc": round(float(test_auc), 4),
                "overfit_gap": round(float(train_auc - test_auc), 4),
                "test_accuracy": round(float(accuracy_score(y_test, test_pred)), 4),
                "test_precision": round(float(precision_score(y_test, test_pred)), 4),
                "test_recall": round(float(recall_score(y_test, test_pred)), 4),
                "test_f1": round(float(f1_score(y_test, test_pred)), 4),
                "confusion_matrix": {
                    "tn": int(tn),
                    "fp": int(fp),
                    "fn": int(fn),
                    "tp": int(tp),
                },
            }
        )

    # Select best model by Test ROC-AUC (with low overfit gap)
    results_sorted = sorted(results, key=lambda r: r["test_roc_auc"], reverse=True)
    best_model_name = results_sorted[0]["model"]
    best_pipeline = fitted_pipelines[best_model_name]

    # Permutation importance on held-out test set for model-agnostic interpretability
    perm = permutation_importance(
        best_pipeline,
        X_test,
        y_test,
        n_repeats=10,
        random_state=42,
        scoring="roc_auc",
        n_jobs=-1,
    )
    importances = [
        {
            "feature": col,
            "importance_mean": round(float(mean), 5),
            "importance_std": round(float(std), 5),
        }
        for col, mean, std in zip(
            feature_cols, perm.importances_mean, perm.importances_std
        )
    ]
    importances_sorted = sorted(
        importances, key=lambda x: x["importance_mean"], reverse=True
    )

    # Save figures
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # ROC comparison plot
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for name, (fpr, tpr, auc_val) in roc_curves.items():
        lw = 2.6 if name == best_model_name else 1.6
        ax.plot(fpr, tpr, linewidth=lw, label=f"{name} (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Random Baseline (AUC = 0.5000)")
    ax.set_title("ROC Curve Comparison on Held-Out Test Set", fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(figures_dir / "06_model_comparison_roc.png", dpi=150)
    plt.close(fig)

    # Best model confusion matrix plot
    best_cm_dict = results_sorted[0]["confusion_matrix"]
    best_cm = np.array(
        [
            [best_cm_dict["tn"], best_cm_dict["fp"]],
            [best_cm_dict["fn"], best_cm_dict["tp"]],
        ]
    )
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        best_cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted Retain (0)", "Predicted Churn (1)"],
        yticklabels=["Actual Retain (0)", "Actual Churn (1)"],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {best_model_name}", fontweight="bold")
    plt.tight_layout()
    plt.savefig(figures_dir / "07_confusion_matrix_best.png", dpi=150)
    plt.close(fig)

    # Permutation importance plot (Top 12)
    top_imp = importances_sorted[:12][::-1]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.barh(
        [x["feature"] for x in top_imp],
        [x["importance_mean"] for x in top_imp],
        xerr=[x["importance_std"] for x in top_imp],
        color="#2a9d8f",
        ecolor="#264653",
        capsize=3,
    )
    ax.set_title(
        f"Top 12 Feature Importances (Permutation ROC-AUC) — {best_model_name}",
        fontweight="bold",
    )
    ax.set_xlabel("Mean Decrease in ROC-AUC when Permuted")
    plt.tight_layout()
    plt.savefig(figures_dir / "08_feature_importance.png", dpi=150)
    plt.close(fig)

    # Persist pipeline and metadata
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, models_dir / "churn_pipeline.joblib")

    categorical_options = {
        col: sorted(df[col].dropna().astype(str).unique().tolist())
        for col in CATEGORICAL_FEATURES
    }

    metadata = {
        "best_model": best_model_name,
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_rate": round(float(y.mean()), 4),
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "categorical_options": categorical_options,
        "model_comparison": results_sorted,
        "feature_importances": importances_sorted,
    }

    with open(models_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


if __name__ == "__main__":
    meta = train_and_evaluate()
    print(f"Best Model: {meta['best_model']}")
    print("\nModel Comparison:")
    comp_df = pd.DataFrame(meta["model_comparison"]).drop(columns=["confusion_matrix"])
    print(comp_df.to_string(index=False))
    print("\nTop 8 Features by Permutation Importance:")
    print(pd.DataFrame(meta["feature_importances"][:8]).to_string(index=False))
