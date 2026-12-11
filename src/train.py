import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
# Columns that identify a person or carry no information (matched ignoring case, spaces, underscores)
DROP_NORM = {"employeecount", "employeenumber", "employeeid", "empid", "id", "name",
             "employeename", "fullname", "over18", "standardhours"}


def _norm(c):
    return c.lower().replace("_", "").replace(" ", "")


def load_data(path):
    df = pd.read_csv(path)
    df["Attrition"] = df["Attrition"].map({"Yes": 1, "No": 0})
    df = df.drop(columns=[c for c in df.columns if _norm(c) in DROP_NORM])
    return df


def main(data_path):
    df = load_data(data_path)
    X, y = df.drop("Attrition", axis=1), df["Attrition"]

    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    num_cols = X.select_dtypes(include="number").columns.tolist()

    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    results, fitted = {}, {}
    for name, clf in candidates.items():
        pipe = Pipeline([("pre", pre), ("clf", clf)])
        pipe.fit(X_train, y_train)
        prob = pipe.predict_proba(X_test)[:, 1]
        results[name] = round(roc_auc_score(y_test, prob), 4)
        fitted[name] = pipe
        print(f"{name:20s} ROC-AUC = {results[name]}")

    best_name = max(results, key=results.get)
    best = fitted[best_name]
    print(f"\nBest model: {best_name}\n")

    pred = best.predict(X_test)
    print(classification_report(y_test, pred, target_names=["Stayed", "Left"]))

    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)

    # Save model + defaults used by the Streamlit app
    joblib.dump(best, ROOT / "models" / "attrition_model.joblib")
    meta = {
        "best_model": best_name,
        "roc_auc": results,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "num_defaults": {c: float(X[c].median()) for c in num_cols},
        "num_ranges": {c: [float(X[c].min()), float(X[c].max())] for c in num_cols},
        "cat_options": {c: sorted(X[c].unique().tolist()) for c in cat_cols},
        "cat_defaults": {c: X[c].mode()[0] for c in cat_cols},
    }
    (ROOT / "models" / "meta.json").write_text(json.dumps(meta, indent=2))

    # Confusion matrix
    fig, ax = plt.subplots()
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=["Stayed", "Left"], ax=ax, cmap="Blues")
    ax.set_title(f"Confusion Matrix - {best_name}")
    fig.savefig(ROOT / "reports" / "confusion_matrix.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Feature importance
    names = best.named_steps["pre"].get_feature_names_out()
    clf = best.named_steps["clf"]
    imp = clf.feature_importances_ if hasattr(clf, "feature_importances_") else np.abs(clf.coef_[0])
    top = pd.Series(imp, index=names).sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(7, 5))
    top.plot.barh(ax=ax, color="#4c78a8")
    ax.set_title("Top 15 factors linked to attrition")
    fig.savefig(ROOT / "reports" / "feature_importance.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    print("Saved: models/attrition_model.joblib, models/meta.json, reports/*.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "HR-Employee-Attrition.csv"))
    main(ap.parse_args().data)