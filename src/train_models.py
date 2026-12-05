from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
PREDICTIONS = ROOT / "data" / "predictions"


def build_preprocessor(columns: list[str]) -> ColumnTransformer:
    categorical = ["channel"]
    numeric = [c for c in columns if c not in categorical]
    return ColumnTransformer(
        [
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


def supervised_registry() -> dict[str, object]:
    return {
        "dummy_most_frequent": DummyClassifier(strategy="most_frequent"),
        "logreg_balanced": LogisticRegression(max_iter=5000, class_weight="balanced"),
        "rf_balanced": RandomForestClassifier(
            n_estimators=400,
            random_state=42,
            class_weight="balanced_subsample",
            min_samples_leaf=2,
            n_jobs=-1,
        ),
        "hgb": HistGradientBoostingClassifier(
            random_state=42,
            max_depth=6,
            learning_rate=0.05,
        ),
    }


def anomaly_scores(pipe: Pipeline, x: pd.DataFrame) -> np.ndarray:
    """Map model outputs to an anomaly score in [0, 1] (higher = more anomalous)."""
    model = pipe.named_steps["model"]
    if isinstance(model, IsolationForest):
        # sklearn: larger decision_function => more normal; invert for anomaly.
        raw = -pipe.decision_function(x)
        lo, hi = float(np.min(raw)), float(np.max(raw))
        return (raw - lo) / (hi - lo + 1e-9)
    if hasattr(model, "predict_proba"):
        return pipe.predict_proba(x)[:, 1]
    if hasattr(pipe, "decision_function"):
        raw = pipe.decision_function(x)
        lo, hi = float(np.min(raw)), float(np.max(raw))
        return (raw - lo) / (hi - lo + 1e-9)
    return pipe.predict(x).astype(float)


def score_from_scores(y_valid: pd.Series, scores: np.ndarray) -> dict:
    best = None
    for i in range(5, 96):
        threshold = i / 100
        preds = (scores >= threshold).astype(int)
        f1 = f1_score(y_valid, preds, zero_division=0)
        if best is None or f1 > best["f1"]:
            best = {"threshold": threshold, "f1": f1, "preds": preds}

    preds = best["preds"]
    return {
        "threshold": round(best["threshold"], 2),
        "f1": round(f1_score(y_valid, preds, zero_division=0), 4),
        "precision": round(precision_score(y_valid, preds, zero_division=0), 4),
        "recall": round(recall_score(y_valid, preds, zero_division=0), 4),
        "accuracy": round(accuracy_score(y_valid, preds), 4),
        "pr_auc": round(average_precision_score(y_valid, scores), 4),
        "roc_auc": round(roc_auc_score(y_valid, scores), 4),
        "confusion_matrix": confusion_matrix(y_valid, preds).tolist(),
    }


def score_model(pipe: Pipeline, x_valid: pd.DataFrame, y_valid: pd.Series) -> dict:
    return score_from_scores(y_valid, anomaly_scores(pipe, x_valid))


def fit_isolation_forest(
    pre: ColumnTransformer,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    contamination: float = 0.2,
) -> Pipeline:
    """Fit Isolation Forest on normal rows only (classic novelty setup)."""
    normals = x_train.loc[y_train == 0]
    pipe = Pipeline(
        [
            ("pre", pre),
            (
                "model",
                IsolationForest(
                    n_estimators=400,
                    contamination=contamination,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipe.fit(normals)
    return pipe


def cv_isolation_forest(
    pre: ColumnTransformer,
    x: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
    contamination: float = 0.2,
) -> dict:
    f1s, precs, recs, pras, rocs = [], [], [], [], []
    for train_idx, valid_idx in cv.split(x, y):
        x_tr, x_va = x.iloc[train_idx], x.iloc[valid_idx]
        y_tr, y_va = y.iloc[train_idx], y.iloc[valid_idx]
        pipe = fit_isolation_forest(pre, x_tr, y_tr, contamination=contamination)
        metrics = score_model(pipe, x_va, y_va)
        f1s.append(metrics["f1"])
        precs.append(metrics["precision"])
        recs.append(metrics["recall"])
        pras.append(metrics["pr_auc"])
        rocs.append(metrics["roc_auc"])
    return {
        "model": "isolation_forest_normals",
        "f1_mean": round(float(np.mean(f1s)), 4),
        "f1_std": round(float(np.std(f1s)), 4),
        "precision_mean": round(float(np.mean(precs)), 4),
        "recall_mean": round(float(np.mean(recs)), 4),
        "pr_auc_mean": round(float(np.mean(pras)), 4),
        "roc_auc_mean": round(float(np.mean(rocs)), 4),
    }


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    PREDICTIONS.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(RAW / "train.csv")
    test = pd.read_csv(RAW / "test.csv")

    x = train.drop(columns=["anomaly", "id"])
    y = train["anomaly"]
    x_test = test.drop(columns=["id"])
    contamination = float(y.mean())

    x_train, x_valid, y_train, y_valid = train_test_split(
        x, y, test_size=0.25, random_state=42, stratify=y
    )

    pre = build_preprocessor(list(x.columns))
    holdout_results = []

    for name, model in supervised_registry().items():
        pipe = Pipeline([("pre", pre), ("model", model)])
        pipe.fit(x_train, y_train)
        metrics = score_model(pipe, x_valid, y_valid)
        holdout_results.append({"model": name, **metrics})

    if_pipe = fit_isolation_forest(pre, x_train, y_train, contamination=contamination)
    if_metrics = score_model(if_pipe, x_valid, y_valid)
    holdout_results.append({"model": "isolation_forest_normals", **if_metrics})

    holdout_results = sorted(holdout_results, key=lambda row: row["f1"], reverse=True)
    (PROCESSED / "model_results_no_id.json").write_text(
        json.dumps(holdout_results, indent=2), encoding="utf-8"
    )

    cv_rows = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for name, model in supervised_registry().items():
        if name == "dummy_most_frequent":
            continue
        pipe = Pipeline([("pre", pre), ("model", model)])
        scores = cross_validate(
            pipe,
            x,
            y,
            cv=cv,
            scoring=["f1", "precision", "recall", "average_precision", "roc_auc"],
            n_jobs=-1,
        )
        cv_rows.append(
            {
                "model": name,
                "f1_mean": round(scores["test_f1"].mean(), 4),
                "f1_std": round(scores["test_f1"].std(), 4),
                "precision_mean": round(scores["test_precision"].mean(), 4),
                "recall_mean": round(scores["test_recall"].mean(), 4),
                "pr_auc_mean": round(scores["test_average_precision"].mean(), 4),
                "roc_auc_mean": round(scores["test_roc_auc"].mean(), 4),
            }
        )

    cv_rows.append(cv_isolation_forest(pre, x, y, cv, contamination=contamination))
    cv_rows = sorted(cv_rows, key=lambda row: row["f1_mean"], reverse=True)
    (PROCESSED / "cv_results_no_id.json").write_text(
        json.dumps(cv_rows, indent=2), encoding="utf-8"
    )

    best_name = holdout_results[0]["model"]
    best_threshold = holdout_results[0]["threshold"]
    if best_name == "isolation_forest_normals":
        final_pipe = fit_isolation_forest(pre, x, y, contamination=contamination)
        test_scores = anomaly_scores(final_pipe, x_test)
    else:
        final_pipe = Pipeline(
            [("pre", pre), ("model", supervised_registry()[best_name])]
        )
        final_pipe.fit(x, y)
        test_scores = anomaly_scores(final_pipe, x_test)

    test_pred = (test_scores >= best_threshold).astype(int)
    stem = f"submission_{best_name}_thr_{str(best_threshold).replace('.', '')}"
    submission = pd.DataFrame({"id": test["id"], "anomaly": test_pred})
    submission.to_csv(PREDICTIONS / f"{stem}.csv", index=False)
    (PREDICTIONS / f"{stem}_meta.json").write_text(
        json.dumps(
            {
                "model": best_name,
                "threshold": best_threshold,
                "positive_predictions": int(test_pred.sum()),
                "total_rows": int(len(test_pred)),
                "mean_score": float(np.mean(test_scores)),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Keep the historical RF export name when RF still wins.
    if best_name == "rf_balanced":
        submission.to_csv(PREDICTIONS / "submission_rf_threshold_049_no_id.csv", index=False)


if __name__ == "__main__":
    main()
