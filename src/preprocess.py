"""Data loading, domain filtering, chronological splitting, feature engineering, and scaling.

Key leakage-prevention guarantees:
1. Domain filtering retains only TRANSFER and CASH_OUT transactions (where 100% of
   PaySim fraud occurs).
2. Train / validation / test splits are partitioned strictly along `step` boundaries
   (70% / 15% / 15% by transaction volume) so no timestamp straddles two splits.
3. All engineered features are strictly stateless row-wise transforms, ensuring
   identical feature computation between offline training and online FastAPI serving.
4. `RobustScaler` is fit exclusively on legitimate (`isFraud == 0`) training rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

VALID_TX_TYPES: tuple[str, str] = ("TRANSFER", "CASH_OUT")

REQUIRED_RAW_COLUMNS: tuple[str, ...] = (
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
)

CONTINUOUS_FEATURES: tuple[str, ...] = (
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "orig_balance_diff",
    "dest_balance_diff",
    "amount_to_orig_ratio",
)

PASSTHROUGH_FEATURES: tuple[str, ...] = (
    "is_account_emptied",
    "hour_sin",
    "hour_cos",
    "type_TRANSFER",
    "type_CASH_OUT",
)

FEATURE_COLUMNS: tuple[str, ...] = CONTINUOUS_FEATURES + PASSTHROUGH_FEATURES

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "paysim.csv"


@dataclass(frozen=True)
class SplitMetadata:
    """Summary of chronological step boundaries for reproducibility and auditing."""

    train_step_range: tuple[int, int]
    val_step_range: tuple[int, int]
    test_step_range: tuple[int, int]
    n_train_total: int
    n_train_legit: int
    n_val: int
    n_val_fraud: int
    n_test: int
    n_test_fraud: int


@dataclass
class PreprocessedData:
    """Scaled arrays and labels ready for training and evaluation."""

    X_train_legit: np.ndarray
    X_val_legit: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    val_amounts: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    test_amounts: np.ndarray
    scaler: RobustScaler
    feature_names: tuple[str, ...]
    metadata: SplitMetadata


def load_raw_data(
    csv_path: Path | str = DEFAULT_DATA_PATH,
    sample_rows: int | None = None,
) -> pd.DataFrame:
    """Load PaySim CSV with a clear, actionable error if the dataset is missing."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"PaySim dataset not found at '{path}'.\n"
            "To run with the real dataset:\n"
            "  1. Download PaySim from Kaggle (PS_20174392719_1491204439457_log.csv)\n"
            "  2. Save it to: data/paysim.csv\n"
            "Or generate a synthetic fallback dataset for local testing:\n"
            "  python data/generate_sample_data.py"
        )

    usecols = list(REQUIRED_RAW_COLUMNS) + ["isFraud"]
    dtypes = {
        "step": "int32",
        "type": "category",
        "amount": "float64",
        "oldbalanceOrg": "float64",
        "newbalanceOrig": "float64",
        "oldbalanceDest": "float64",
        "newbalanceDest": "float64",
        "isFraud": "int8",
    }
    df = pd.read_csv(path, usecols=usecols, dtype=dtypes, nrows=sample_rows)
    return df


def filter_domain_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only TRANSFER and CASH_OUT rows (the only PaySim types with fraud)."""
    filtered = df[df["type"].isin(VALID_TX_TYPES)].copy()
    if filtered.empty:
        raise ValueError(
            f"No rows left after filtering to {VALID_TX_TYPES}. Check input data."
        )
    return filtered


def chronological_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split chronologically along strict `step` boundaries (70% train / 15% val / 15% test).

    Using `step` boundaries rather than raw row indices guarantees that concurrent
    transactions from the same hour (`step`) never appear in both train and validation
    (or validation and test).
    """
    if not (0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError("train_frac and val_frac must be positive and sum to < 1.0.")

    df_sorted = df.sort_values("step", kind="mergesort").reset_index(drop=True)
    step_counts = df_sorted.groupby("step", sort=True).size()
    unique_steps = step_counts.index.to_numpy()

    if len(unique_steps) < 3:
        raise ValueError(
            f"Need at least 3 unique `step` values for a 3-way chronological split, "
            f"found {len(unique_steps)}. Increase --sample_rows."
        )

    cum_frac = step_counts.cumsum().to_numpy() / len(df_sorted)

    # Locate the step indices closest to target cumulative volume while leaving >=1 step per split.
    train_idx = int(np.searchsorted(cum_frac, train_frac, side="left"))
    train_idx = min(max(train_idx, 0), len(unique_steps) - 3)

    val_idx = int(np.searchsorted(cum_frac, train_frac + val_frac, side="left"))
    val_idx = min(max(val_idx, train_idx + 1), len(unique_steps) - 2)

    train_end_step = int(unique_steps[train_idx])
    val_end_step = int(unique_steps[val_idx])

    train_df = df_sorted[df_sorted["step"] <= train_end_step].copy()
    val_df = df_sorted[
        (df_sorted["step"] > train_end_step) & (df_sorted["step"] <= val_end_step)
    ].copy()
    test_df = df_sorted[df_sorted["step"] > val_end_step].copy()

    # Guardrail assertions against temporal leakage
    assert int(train_df["step"].max()) < int(val_df["step"].min()), "Train/val step overlap!"
    assert int(val_df["step"].max()) < int(test_df["step"].min()), "Val/test step overlap!"

    return train_df, val_df, test_df


def _signed_log1p(values: np.ndarray) -> np.ndarray:
    """Monotonic variance-stabilizing transform for heavy-tailed signed financial amounts."""
    return np.sign(values) * np.log1p(np.abs(values))


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute domain-engineered features from raw PaySim transaction columns.

    Stateless row-wise transformation shared between batch training and live API inference:
    - `orig_balance_diff`: origin accounting discrepancy (`oldbalanceOrg - newbalanceOrig - amount`)
    - `dest_balance_diff`: destination accounting discrepancy (`newbalanceDest - oldbalanceDest - amount`)
    - `amount_to_orig_ratio`: safe ratio of `amount / oldbalanceOrg` (0 when `oldbalanceOrg <= 0`)
    - `is_account_emptied`: 1.0 if a funded origin account drops to exact zero balance
    - `hour_sin`, `hour_cos`: cyclical encoding of `step % 24`
    - `type_TRANSFER`, `type_CASH_OUT`: deterministic one-hot encoding of transaction type
    """
    missing = [col for col in REQUIRED_RAW_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for feature engineering: {missing}")

    amount = df["amount"].to_numpy(dtype=np.float64)
    old_orig = df["oldbalanceOrg"].to_numpy(dtype=np.float64)
    new_orig = df["newbalanceOrig"].to_numpy(dtype=np.float64)
    old_dest = df["oldbalanceDest"].to_numpy(dtype=np.float64)
    new_dest = df["newbalanceDest"].to_numpy(dtype=np.float64)
    step = df["step"].to_numpy(dtype=np.float64)
    tx_type = df["type"].astype(str).to_numpy()

    # Round accounting residuals to 2 decimal places to eliminate IEEE-754 subtraction
    # dust (e.g. 1.6e-10), which otherwise creates a near-zero IQR in RobustScaler.
    orig_balance_diff = np.round(old_orig - new_orig - amount, 2)
    dest_balance_diff = np.round(new_dest - old_dest - amount, 2)

    # Avoid division-by-zero blowup on the ~47% of PaySim rows where oldbalanceOrg == 0
    amount_to_orig_ratio = np.divide(
        amount,
        old_orig,
        out=np.zeros_like(amount, dtype=np.float64),
        where=old_orig > 0.0,
    )
    is_account_emptied = ((old_orig > 0.0) & (new_orig == 0.0)).astype(np.float32)

    hour = step % 24.0
    angle = 2.0 * np.pi * hour / 24.0
    hour_sin = np.sin(angle).astype(np.float32)
    hour_cos = np.cos(angle).astype(np.float32)

    type_transfer = (tx_type == "TRANSFER").astype(np.float32)
    type_cash_out = (tx_type == "CASH_OUT").astype(np.float32)

    features = pd.DataFrame(
        {
            "amount": amount,
            "oldbalanceOrg": old_orig,
            "newbalanceOrig": new_orig,
            "oldbalanceDest": old_dest,
            "newbalanceDest": new_dest,
            "orig_balance_diff": orig_balance_diff,
            "dest_balance_diff": dest_balance_diff,
            "amount_to_orig_ratio": amount_to_orig_ratio,
            "is_account_emptied": is_account_emptied,
            "hour_sin": hour_sin,
            "hour_cos": hour_cos,
            "type_TRANSFER": type_transfer,
            "type_CASH_OUT": type_cash_out,
        },
        index=df.index,
    )
    return features[list(FEATURE_COLUMNS)]


def fit_scaler(legit_train_features: pd.DataFrame, min_iqr: float = 1e-3) -> RobustScaler:
    """Fit RobustScaler strictly on continuous features of legitimate training rows.

    Features whose IQR collapses near zero (e.g., >75% of legitimate rows have exact
    zero residual) are clamped to scale=1.0 to match sklearn's zero-IQR behavior and
    prevent catastrophic feature blow-up from floating-point rounding dust.
    """
    cont = _signed_log1p(legit_train_features[list(CONTINUOUS_FEATURES)].to_numpy(dtype=np.float64))
    scaler = RobustScaler()
    scaler.fit(cont)
    scaler.scale_ = np.where(scaler.scale_ < min_iqr, 1.0, scaler.scale_)
    return scaler


def transform_features(features_df: pd.DataFrame, scaler: RobustScaler) -> np.ndarray:
    """Apply signed-log1p + fitted RobustScaler to continuous features and concat passthroughs.

    Bounded cyclical (`[-1, 1]`) and binary (`{0, 1}`) features are passed through
    unscaled so their geometry is preserved.
    """
    cont_raw = features_df[list(CONTINUOUS_FEATURES)].to_numpy(dtype=np.float64)
    cont_scaled = scaler.transform(_signed_log1p(cont_raw))
    passthrough = features_df[list(PASSTHROUGH_FEATURES)].to_numpy(dtype=np.float64)
    return np.hstack([cont_scaled, passthrough]).astype(np.float32)


def transform_single_transaction(
    payload: Mapping[str, float | int | str],
    scaler: RobustScaler,
) -> np.ndarray:
    """Transform a single raw transaction dict (used by the FastAPI endpoint)."""
    tx_type = str(payload["type"]).upper()
    if tx_type not in VALID_TX_TYPES:
        raise ValueError(f"Unsupported transaction type '{tx_type}'. Expected one of {VALID_TX_TYPES}.")

    row = pd.DataFrame([{**payload, "type": tx_type}])
    features = engineer_features(row)
    return transform_features(features, scaler)


def prepare_datasets(
    csv_path: Path | str = DEFAULT_DATA_PATH,
    sample_rows: int | None = None,
    scaler: RobustScaler | None = None,
) -> PreprocessedData:
    """End-to-end leak-free preprocessing pipeline returning scaled train/val/test arrays.

    If `scaler` is provided (e.g., during standalone evaluation), it is reused directly;
    otherwise a fresh `RobustScaler` is fit strictly on legitimate training rows.
    """
    raw_df = load_raw_data(csv_path=csv_path, sample_rows=sample_rows)
    filtered_df = filter_domain_transactions(raw_df)
    train_df, val_df, test_df = chronological_split(filtered_df)

    # Filter training set to legitimate transactions ONLY for unsupervised autoencoder learning
    train_legit_df = train_df[train_df["isFraud"] == 0]
    val_legit_df = val_df[val_df["isFraud"] == 0]

    if train_legit_df.empty or val_legit_df.empty:
        raise ValueError("Legitimate training or validation split is empty.")

    train_legit_feats = engineer_features(train_legit_df)
    val_feats = engineer_features(val_df)
    val_legit_mask = (val_df["isFraud"].to_numpy() == 0)
    test_feats = engineer_features(test_df)

    fitted_scaler = scaler if scaler is not None else fit_scaler(train_legit_feats)

    X_train_legit = transform_features(train_legit_feats, fitted_scaler)
    X_val = transform_features(val_feats, fitted_scaler)
    X_val_legit = X_val[val_legit_mask]
    X_test = transform_features(test_feats, fitted_scaler)

    y_val = val_df["isFraud"].to_numpy(dtype=np.int8)
    y_test = test_df["isFraud"].to_numpy(dtype=np.int8)

    metadata = SplitMetadata(
        train_step_range=(int(train_df["step"].min()), int(train_df["step"].max())),
        val_step_range=(int(val_df["step"].min()), int(val_df["step"].max())),
        test_step_range=(int(test_df["step"].min()), int(test_df["step"].max())),
        n_train_total=len(train_df),
        n_train_legit=len(train_legit_df),
        n_val=len(val_df),
        n_val_fraud=int(y_val.sum()),
        n_test=len(test_df),
        n_test_fraud=int(y_test.sum()),
    )

    return PreprocessedData(
        X_train_legit=X_train_legit,
        X_val_legit=X_val_legit,
        X_val=X_val,
        y_val=y_val,
        val_amounts=val_df["amount"].to_numpy(dtype=np.float64),
        X_test=X_test,
        y_test=y_test,
        test_amounts=test_df["amount"].to_numpy(dtype=np.float64),
        scaler=fitted_scaler,
        feature_names=FEATURE_COLUMNS,
        metadata=metadata,
    )


def describe_split(meta: SplitMetadata) -> str:
    """Format a concise human-readable summary of chronological split statistics."""
    val_rate = 100.0 * meta.n_val_fraud / max(meta.n_val, 1)
    test_rate = 100.0 * meta.n_test_fraud / max(meta.n_test, 1)
    return (
        f"Chronological Split Summary (TRANSFER & CASH_OUT only):\n"
        f"  Train: steps {meta.train_step_range[0]}..{meta.train_step_range[1]} | "
        f"{meta.n_train_total:,} total -> {meta.n_train_legit:,} legitimate used for training\n"
        f"  Val:   steps {meta.val_step_range[0]}..{meta.val_step_range[1]} | "
        f"{meta.n_val:,} total ({meta.n_val_fraud:,} fraud, {val_rate:.3f}%)\n"
        f"  Test:  steps {meta.test_step_range[0]}..{meta.test_step_range[1]} | "
        f"{meta.n_test:,} total ({meta.n_test_fraud:,} fraud, {test_rate:.3f}%)"
    )
