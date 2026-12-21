from __future__ import annotations

import numpy as np
import pandas as pd

from hr_attrition.config import (
    BOOLEAN,
    CATEGORICAL,
    DATA_PATH,
    FEATURES,
    ID_COL,
    NUMERIC,
    POSITIVE,
    SEED,
    TARGET,
    TRAIN_FRACTION,
    VALID_FRACTION,
)


def load_employees(path=DATA_PATH) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if ID_COL in frame.columns:
        frame = frame.sort_values(ID_COL, kind="mergesort").reset_index(drop=True)
    return frame


def validate_employees(frame: pd.DataFrame) -> dict:
    missing = [column for column in FEATURES + [TARGET] if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    nulls = int(frame[FEATURES + [TARGET]].isna().sum().sum())
    if nulls:
        raise ValueError(f"Unexpected nulls: {nulls}")
    labels = set(frame[TARGET].astype(str).unique())
    if not labels <= {POSITIVE, "No"}:
        raise ValueError(f"Unexpected labels: {sorted(labels)}")
    duplicate_rows = int(frame.duplicated(subset=FEATURES).sum())
    return {
        "rows": int(len(frame)),
        "nulls": nulls,
        "duplicate_feature_rows": duplicate_rows,
        "columns": len(FEATURES),
    }


def encode_target(frame: pd.DataFrame) -> np.ndarray:
    return (frame[TARGET].astype(str) == POSITIVE).to_numpy(dtype=np.int8)


def category_levels(frame: pd.DataFrame) -> dict[str, list[str]]:
    return {column: sorted(frame[column].astype(str).unique().tolist()) for column in CATEGORICAL}


def feature_frame(frame: pd.DataFrame, levels: dict[str, list[str]] | None = None) -> pd.DataFrame:
    out = frame.loc[:, FEATURES].copy()
    for column in NUMERIC:
        out[column] = pd.to_numeric(out[column], errors="coerce")
    for column in BOOLEAN:
        out[column] = out[column].astype(int)
    owned = levels if levels is not None else category_levels(frame)
    for column in CATEGORICAL:
        out[column] = pd.Categorical(out[column].astype(str), categories=owned[column])
    return out


def stratified_split(
    y: np.ndarray,
    train_fraction: float = TRAIN_FRACTION,
    valid_fraction: float = VALID_FRACTION,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split each class in order. O(n) after the per-class shuffle."""
    if train_fraction + valid_fraction >= 1:
        raise ValueError("train_fraction + valid_fraction must leave a test slice")
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    train_parts: list[np.ndarray] = []
    valid_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []
    for label in np.unique(y):
        index = np.flatnonzero(y == label)
        rng.shuffle(index)
        n_train = int(len(index) * train_fraction)
        n_valid = int(len(index) * valid_fraction)
        train_parts.append(index[:n_train])
        valid_parts.append(index[n_train : n_train + n_valid])
        test_parts.append(index[n_train + n_valid :])
    return (
        np.sort(np.concatenate(train_parts)),
        np.sort(np.concatenate(valid_parts)),
        np.sort(np.concatenate(test_parts)),
    )
