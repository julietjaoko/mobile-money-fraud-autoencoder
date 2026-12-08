"""Train the Autoencoder strictly on legitimate (`isFraud == 0`) transactions.

Usage:
    # Fast CPU smoke test on 500k raw rows
    python -m src.train --sample_rows 500000

    # Full dataset training
    python -m src.train
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import tensorflow as tf
from tensorflow import keras

from src.model import build_autoencoder, make_autoencoder_dataset
from src.preprocess import DEFAULT_DATA_PATH, describe_split, prepare_datasets

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DEFAULT_LOGS_DIR = PROJECT_ROOT / "logs" / "tensorboard"


def set_global_seed(seed: int) -> None:
    """Set deterministic seeds across NumPy and TensorFlow."""
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a Mobile Money Fraud Detection Autoencoder on PaySim."
    )
    parser.add_argument(
        "--data_path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to paysim.csv (default: data/paysim.csv).",
    )
    parser.add_argument(
        "--sample_rows",
        type=int,
        default=None,
        help="Optional row cap for fast CPU iteration (e.g., 500000). Default: full dataset.",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Maximum training epochs.")
    parser.add_argument("--batch_size", type=int, default=1024, help="Mini-batch size.")
    parser.add_argument("--learning_rate", type=float, default=1e-3, help="Initial Adam learning rate.")
    parser.add_argument("--latent_dim", type=int, default=6, help="Bottleneck dimensionality.")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout rate in hidden blocks.")
    parser.add_argument(
        "--artifacts_dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help="Output directory for saved model and scaler.",
    )
    parser.add_argument(
        "--logs_dir",
        type=Path,
        default=DEFAULT_LOGS_DIR,
        help="Root directory for TensorBoard logs.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def train(args: argparse.Namespace) -> None:
    set_global_seed(args.seed)

    print(
        f"Loading and preprocessing data from {args.data_path} "
        f"(sample_rows={args.sample_rows})..."
    )
    data = prepare_datasets(csv_path=args.data_path, sample_rows=args.sample_rows)
    print(describe_split(data.metadata))

    train_ds = make_autoencoder_dataset(
        data.X_train_legit,
        batch_size=args.batch_size,
        shuffle=True,
        seed=args.seed,
    )
    # Monitor reconstruction loss on LEGITIMATE validation rows so EarlyStopping
    # tracks generalization of normal behavior rather than fraud reconstruction noise.
    val_legit_ds = make_autoencoder_dataset(
        data.X_val_legit,
        batch_size=args.batch_size,
        shuffle=False,
        seed=args.seed,
    )

    model = build_autoencoder(
        input_dim=data.X_train_legit.shape[1],
        hidden_dims=(64, 32),
        latent_dim=args.latent_dim,
        dropout_rate=args.dropout,
        learning_rate=args.learning_rate,
    )
    model.summary()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    tb_log_dir = args.logs_dir / run_id
    tb_log_dir.mkdir(parents=True, exist_ok=True)

    callbacks: list[keras.callbacks.Callback] = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=6,
            min_delta=1e-5,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
        keras.callbacks.TensorBoard(
            log_dir=str(tb_log_dir),
            histogram_freq=0,
            write_graph=True,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_legit_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1,
    )

    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.artifacts_dir / "autoencoder.keras"
    scaler_path = args.artifacts_dir / "scaler.joblib"
    meta_path = args.artifacts_dir / "train_metadata.json"

    model.save(model_path)
    joblib.dump(data.scaler, scaler_path)

    val_losses = history.history.get("val_loss", [])
    metadata_payload = {
        "trained_at_utc": run_id,
        "data_path": str(args.data_path),
        "sample_rows": args.sample_rows,
        "feature_names": list(data.feature_names),
        "input_dim": int(data.X_train_legit.shape[1]),
        "latent_dim": args.latent_dim,
        "epochs_completed": len(val_losses),
        "best_val_loss": float(min(val_losses)) if val_losses else None,
        "split": asdict(data.metadata),
    }
    meta_path.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")

    print("\nTraining complete. Saved artifacts:")
    print(f"  Model:       {model_path}")
    print(f"  Scaler:      {scaler_path}")
    print(f"  Metadata:    {meta_path}")
    print(f"  TensorBoard: {tb_log_dir}")


def main() -> None:
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
