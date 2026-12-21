"""The class-guide model, as a retrainable function.

Same order as the notebook: clean, train-only fences, stratified split,
plain and balanced logistic regression, best validation F1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from hr_attrition.config import CATEGORICAL, DATA_PATH, SEED


def fences(values: np.ndarray) -> tuple[float, float]:
    q1, q3 = np.percentile(values, [25, 75])
    iqr = q3 - q1
    return float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)


def prepare(frame: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    df = frame.drop(columns=["id"]).copy()
    for col in CATEGORICAL:
        df[col] = df[col].astype(str).str.strip()
    df["uses_ai_tools_at_work"] = df["uses_ai_tools_at_work"].astype(int)
    num_cols = [col for col in df.columns if col not in CATEGORICAL + ["attrition"]]
    if int(df.isna().sum().sum()) != 0:
        raise RuntimeError("table has empty cells")
    if not set(df["attrition"].unique()) <= {"Yes", "No"}:
        raise RuntimeError("label must be Yes or No")
    y = (df["attrition"] == "Yes").to_numpy(dtype=np.int8)
    return df, y, num_cols


def split(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    train_parts, valid_parts, test_parts = [], [], []
    for label in (0, 1):
        index = np.flatnonzero(y == label)
        rng.shuffle(index)
        n_train = int(len(index) * 0.70)
        n_valid = int(len(index) * 0.15)
        train_parts.append(index[:n_train])
        valid_parts.append(index[n_train:n_train + n_valid])
        test_parts.append(index[n_train + n_valid:])
    return (
        np.sort(np.concatenate(train_parts)),
        np.sort(np.concatenate(valid_parts)),
        np.sort(np.concatenate(test_parts)),
    )


def cap(train: pd.DataFrame, valid: pd.DataFrame, test: pd.DataFrame, num_cols: list[str]) -> int:
    moved = 0
    for col in num_cols:
        low, high = fences(train[col].to_numpy(dtype=float))
        before = train[col].to_numpy(dtype=float)
        train[col] = np.clip(before, low, high)
        valid[col] = np.clip(valid[col].to_numpy(dtype=float), low, high)
        test[col] = np.clip(test[col].to_numpy(dtype=float), low, high)
        moved += int(np.sum(before != train[col].to_numpy(dtype=float)))
    return moved


def make_model(num_cols: list[str], balanced: bool) -> Pipeline:
    prep = ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )
    clf = LogisticRegression(
        max_iter=300,
        solver="lbfgs",
        random_state=SEED,
        class_weight="balanced" if balanced else None,
    )
    return Pipeline([("prep", prep), ("model", clf)])


def at_cut(y_true: np.ndarray, probability: np.ndarray, threshold: float) -> dict:
    pred = (probability >= threshold).astype(np.int8)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
    }


def load_table(path=DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def fit(frame: pd.DataFrame) -> dict:
    df, y, num_cols = prepare(frame)
    train_idx, valid_idx, test_idx = split(y)
    train, valid, test = df.iloc[train_idx].copy(), df.iloc[valid_idx].copy(), df.iloc[test_idx].copy()
    moved = cap(train, valid, test, num_cols)
    y_train = (train["attrition"] == "Yes").to_numpy(np.int8)
    y_valid = (valid["attrition"] == "Yes").to_numpy(np.int8)
    y_test = (test["attrition"] == "Yes").to_numpy(np.int8)
    features = num_cols + CATEGORICAL

    models = {
        "plain": make_model(num_cols, False).fit(train[features], y_train),
        "balanced": make_model(num_cols, True).fit(train[features], y_train),
    }
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    curves = {}
    for name, model in models.items():
        probability = model.predict_proba(valid[features])[:, 1]
        curves[name] = pd.DataFrame([at_cut(y_valid, probability, float(t)) for t in grid])

    winner = max(curves, key=lambda name: float(curves[name]["f1"].max()))
    curve = curves[winner]
    best = curve.loc[curve["f1"].idxmax()]
    majority = float(np.mean(y_valid == 0))
    higher = curve[curve["accuracy"] > majority]
    up = higher.loc[higher["f1"].idxmax()] if len(higher) else None

    test_probability = models[winner].predict_proba(test[features])[:, 1]
    test_best = at_cut(y_test, test_probability, float(best["threshold"]))
    test_up = at_cut(y_test, test_probability, float(up["threshold"])) if up is not None else None

    bundle = {
        "model": models[winner],
        "threshold": float(best["threshold"]),
        "numeric": num_cols,
        "categorical": list(CATEGORICAL),
        "choices": {col: sorted(map(str, train[col].unique())) for col in CATEGORICAL},
        "ranges": {
            col: {
                "min": float(train[col].min()),
                "max": float(train[col].max()),
                "median": float(train[col].median()),
            }
            for col in num_cols
        },
        "test": test_best,
        "winner": winner,
        "accuracy_up": None if test_up is None else test_up,
    }
    summary = {
        "rows": int(len(df)),
        "train_rows": int(len(train)),
        "valid_rows": int(len(valid)),
        "test_rows": int(len(test)),
        "fences_moved": int(moved),
        "winner": winner,
        "threshold": float(best["threshold"]),
        "valid_f1": float(best["f1"]),
        "valid_accuracy": float(best["accuracy"]),
        "test_f1": test_best["f1"],
        "test_accuracy": test_best["accuracy"],
        "test_precision": test_best["precision"],
        "test_recall": test_best["recall"],
        "test_roc_auc": test_best["roc_auc"],
        "accuracy_up_threshold": None if up is None else float(up["threshold"]),
        "accuracy_up_f1": None if test_up is None else test_up["f1"],
        "accuracy_up_accuracy": None if test_up is None else test_up["accuracy"],
        "plain_iterations": int(models["plain"].named_steps["model"].n_iter_[0]),
        "balanced_iterations": int(models["balanced"].named_steps["model"].n_iter_[0]),
    }
    return {"bundle": bundle, "summary": summary}
