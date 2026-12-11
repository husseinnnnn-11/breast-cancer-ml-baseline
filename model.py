"""Minimal reproducible scikit-learn classification baseline vs. comparison."""

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main() -> None:
    dataset = load_breast_cancer()
    X = pd.DataFrame(dataset.data, columns=dataset.feature_names)
    y = pd.Series(dataset.target)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    baseline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    baseline.fit(X_train, y_train)
    base_pred = baseline.predict(X_test)

    rf = Pipeline([
        ("model", RandomForestClassifier(n_estimators=200, random_state=42)),
    ])
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)

    print(f"LogisticRegression -> F1: {f1_score(y_test, base_pred):.4f} | Acc: {accuracy_score(y_test, base_pred):.4f}")
    print(f"RandomForest       -> F1: {f1_score(y_test, rf_pred):.4f} | Acc: {accuracy_score(y_test, rf_pred):.4f}")
    print("Confusion Matrix (LogisticRegression):")
    print(confusion_matrix(y_test, base_pred))
    print("Confusion Matrix (RandomForest):")
    print(confusion_matrix(y_test, rf_pred))


if __name__ == "__main__":
    main()
