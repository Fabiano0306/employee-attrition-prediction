"""Employee attrition prediction — training and evaluation.

Downloads the IBM HR Analytics Employee Attrition dataset (fictional sample
data created by IBM) if it is not present locally, trains three classifiers
with a shared preprocessing pipeline, and prints comparable metrics.

Usage:
    python src/train.py
"""

from pathlib import Path
import sys
import urllib.request

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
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

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
IMAGES_DIR = ROOT / "images"
CSV_NAME = "WA_Fn-UseC_-HR-Employee-Attrition.csv"
CSV_PATH = DATA_DIR / CSV_NAME
DATA_URL = (
    "https://raw.githubusercontent.com/prernagoel/"
    "IBM-Employee-Attrition-Analysis-in-Python/master/"
    "WA_Fn-UseC_-HR-Employee-Attrition.csv"
)
RANDOM_STATE = 42

# Constant / identifier columns with no predictive value.
DROP_COLS = ["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"]


def load_data() -> pd.DataFrame:
    """Load the dataset, downloading it first if needed."""
    if not CSV_PATH.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Dataset not found locally. Downloading from:\n  {DATA_URL}")
        try:
            urllib.request.urlretrieve(DATA_URL, CSV_PATH)
        except Exception as exc:  # noqa: BLE001 - surface a helpful message
            print(
                "\nCould not download the dataset automatically "
                f"({exc}).\nPlease download 'WA_Fn-UseC_-HR-Employee-Attrition.csv' "
                "from the IBM HR Analytics Employee Attrition dataset on Kaggle "
                "(see data/SOURCE.md) and place it in the data/ folder, "
                "then run this script again."
            )
            sys.exit(1)
    df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
    return df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            ),
        ]
    )


def build_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=400,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            random_state=RANDOM_STATE
        ),
    }


def evaluate(name, pipe, X_test, y_test) -> dict:
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "model": name,
        "roc_auc": roc_auc_score(y_test, proba),
        "pr_auc": average_precision_score(y_test, proba),
        "recall": recall_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred),
        "confusion_matrix": confusion_matrix(y_test, pred),
        "proba": proba,
    }


def save_roc_chart(results, y_test) -> None:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for r in results:
        fpr, tpr, _ = roc_curve(y_test, r["proba"])
        ax.plot(fpr, tpr, linewidth=2, label=f"{r['model']} (AUC = {r['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1, label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("ROC Curves — Employee Attrition Models (test set)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "roc_curves.png", dpi=200)
    plt.close(fig)


def save_importance_chart(pipe, top_n=15) -> pd.Series:
    """Feature importances from the Random Forest pipeline."""
    preprocessor = pipe.named_steps["preprocess"]
    model = pipe.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()
    importances = pd.Series(model.feature_importances_, index=feature_names)
    top = importances.sort_values(ascending=False).head(top_n)

    fig, ax = plt.subplots(figsize=(8, 6))
    top.iloc[::-1].plot.barh(ax=ax, color="#2a6f97")
    ax.set_xlabel("Random Forest feature importance")
    ax.set_title(f"Top {top_n} Drivers of Attrition (Random Forest)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "feature_importance.png", dpi=200)
    plt.close(fig)
    return top


def main() -> None:
    df = load_data()
    print(f"Dataset shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Attrition rate: {(df['Attrition'] == 'Yes').mean():.1%}")

    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    y = (df["Attrition"] == "Yes").astype(int)
    X = df.drop(columns=["Attrition"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows "
          f"(test positives: {int(y_test.sum())})")

    preprocessor = build_preprocessor(X)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    results, fitted = [], {}
    for name, model in build_models().items():
        pipe = Pipeline([("preprocess", preprocessor), ("model", model)])
        cv_scores = cross_val_score(
            pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1
        )
        pipe.fit(X_train, y_train)
        result = evaluate(name, pipe, X_test, y_test)
        result["cv_roc_auc_mean"] = cv_scores.mean()
        result["cv_roc_auc_std"] = cv_scores.std()
        results.append(result)
        fitted[name] = pipe

    print("\n=== Results (test set, threshold = 0.5) ===")
    header = (f"{'Model':<24}{'CV ROC-AUC':>14}{'ROC-AUC':>10}{'PR-AUC':>9}"
              f"{'Recall':>9}{'Precision':>11}{'F1':>8}")
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['model']:<24}"
            f"{r['cv_roc_auc_mean']:.3f}±{r['cv_roc_auc_std']:.3f}".rjust(14)
            + f"{r['roc_auc']:>10.3f}{r['pr_auc']:>9.3f}{r['recall']:>9.3f}"
            f"{r['precision']:>11.3f}{r['f1']:>8.3f}"
        )
    for r in results:
        print(f"\nConfusion matrix — {r['model']} "
              "(rows = actual [Stay, Leave], cols = predicted):")
        print(r["confusion_matrix"])

    save_roc_chart(results, y_test)
    top = save_importance_chart(fitted["Random Forest"])
    print("\nTop 15 Random Forest feature importances:")
    print(top.round(4).to_string())
    print(f"\nCharts saved to {IMAGES_DIR}/")


if __name__ == "__main__":
    main()
