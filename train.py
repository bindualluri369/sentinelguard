"""SentinelGuard (basic): train a fraud detection model.

Run:  python train.py
Uses creditcard.csv (Kaggle) if it is in this folder, otherwise
generates a synthetic transaction dataset so the project still runs.
"""
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve
from sklearn.model_selection import train_test_split

FEATURES = ["amount", "hour", "is_foreign", "merchant_risk", "device_risk", "txn_last_hour"]


def make_synthetic(n=60000, fraud_rate=0.02, seed=42):
    """Step 1: build a fake bank transaction table (about 2% fraud)."""
    rng = np.random.default_rng(seed)
    fraud = rng.random(n) < fraud_rate
    df = pd.DataFrame({
        "amount": np.where(fraud, rng.lognormal(5.5, 1.0, n), rng.lognormal(3.8, 1.0, n)),
        "hour": np.where(fraud, rng.choice([0, 1, 2, 3, 4, 23], n), rng.integers(7, 23, n)),
        "is_foreign": np.where(fraud, rng.random(n) < 0.6, rng.random(n) < 0.05).astype(int),
        "merchant_risk": np.where(fraud, rng.beta(5, 2, n), rng.beta(2, 5, n)),
        "device_risk": np.where(fraud, rng.beta(5, 2, n), rng.beta(2, 6, n)),
        "txn_last_hour": np.where(fraud, rng.poisson(4, n), rng.poisson(1, n)),
        "is_fraud": fraud.astype(int),
    })
    return df


def load_data():
    if os.path.exists("creditcard.csv"):
        print("Using Kaggle creditcard.csv")
        df = pd.read_csv("creditcard.csv").rename(columns={"Class": "is_fraud"})
        feats = [c for c in df.columns if c != "is_fraud"]
        return df, feats, "kaggle"
    print("creditcard.csv not found, using synthetic data")
    return make_synthetic(), FEATURES, "synthetic"


def main():
    df, feats, source = load_data()
    print(f"Rows: {len(df)}, fraud share: {df['is_fraud'].mean():.2%}")

    X_train, X_test, y_train, y_test = train_test_split(
        df[feats], df["is_fraud"], test_size=0.2, stratify=df["is_fraud"], random_state=42
    )

    # Step 2: class_weight handles the imbalance (few frauds, many normal rows)
    model = RandomForestClassifier(
        n_estimators=200, class_weight="balanced_subsample",
        min_samples_leaf=3, n_jobs=-1, random_state=42,
    )
    model.fit(X_train, y_train)

    # Step 3: pick a threshold that gives at least 80% fraud recall
    scores = model.predict_proba(X_test)[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_test, scores)
    ok = np.where(recall[:-1] >= 0.80)[0]
    threshold = float(thresholds[ok[-1]]) if len(ok) else 0.5
    preds = (scores >= threshold).astype(int)

    print(f"\nChosen threshold: {threshold:.3f}")
    print(classification_report(y_test, preds, digits=3))
    print("Confusion matrix [[TN FP] [FN TP]]:")
    print(confusion_matrix(y_test, preds))

    importance = pd.Series(model.feature_importances_, index=feats).sort_values(ascending=False)
    joblib.dump(
        {"model": model, "features": feats, "threshold": threshold,
         "importance": importance, "source": source},
        "model.joblib",
    )
    print("\nSaved model.joblib")


if __name__ == "__main__":
    main()
