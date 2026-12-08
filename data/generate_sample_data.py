"""Generate a synthetic PaySim-compatible dataset for offline testing.

Use this fallback script only if the real Kaggle PaySim CSV (`data/paysim.csv`)
is not available locally. By default it refuses to overwrite an existing file.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_OUTPUT = Path(__file__).resolve().parent / "paysim.csv"


def generate_synthetic_paysim(
    n_rows: int = 100_000,
    fraud_rate: float = 0.003,
    n_steps: int = 240,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a synthetic DataFrame matching the PaySim schema and fraud dynamics."""
    rng = np.random.default_rng(seed)

    steps = np.sort(rng.integers(1, n_steps + 1, size=n_rows))
    tx_types = rng.choice(
        ["PAYMENT", "CASH_IN", "DEBIT", "TRANSFER", "CASH_OUT"],
        size=n_rows,
        p=[0.34, 0.22, 0.01, 0.08, 0.35],
    )

    # Legitimate baseline distributions (heavy-tailed log-normal amounts & balances)
    amount = np.round(np.exp(rng.normal(loc=10.5, scale=1.4, size=n_rows)), 2)
    oldbalance_org = np.round(
        np.where(rng.random(n_rows) < 0.35, 0.0, np.exp(rng.normal(loc=11.0, scale=1.6, size=n_rows))),
        2,
    )
    newbalance_org = np.round(np.maximum(0.0, oldbalance_org - amount), 2)

    oldbalance_dest = np.round(
        np.where(rng.random(n_rows) < 0.40, 0.0, np.exp(rng.normal(loc=11.5, scale=1.7, size=n_rows))),
        2,
    )
    newbalance_dest = np.round(oldbalance_dest + amount, 2)

    is_fraud = np.zeros(n_rows, dtype=np.int64)
    is_flagged = np.zeros(n_rows, dtype=np.int64)

    # Inject PaySim-like fraud exclusively into TRANSFER and CASH_OUT rows
    eligible_idx = np.flatnonzero(np.isin(tx_types, ["TRANSFER", "CASH_OUT"]))
    n_fraud = max(10, int(len(eligible_idx) * fraud_rate))
    fraud_idx = rng.choice(eligible_idx, size=min(n_fraud, len(eligible_idx)), replace=False)

    is_fraud[fraud_idx] = 1
    fraud_amounts = np.round(np.exp(rng.normal(loc=13.2, scale=1.2, size=len(fraud_idx))), 2)
    amount[fraud_idx] = fraud_amounts
    oldbalance_org[fraud_idx] = fraud_amounts  # Fraudsters drain the entire origin account
    newbalance_org[fraud_idx] = 0.0

    # Destination balance frequently fails to reflect incoming fraud TRANSFERs
    is_transfer_fraud = tx_types[fraud_idx] == "TRANSFER"
    newbalance_dest[fraud_idx] = np.where(
        is_transfer_fraud,
        oldbalance_dest[fraud_idx],
        np.round(oldbalance_dest[fraud_idx] + fraud_amounts, 2),
    )
    is_flagged[fraud_idx] = ((tx_types[fraud_idx] == "TRANSFER") & (fraud_amounts > 200_000)).astype(
        np.int64
    )

    name_orig = [f"C{n:010d}" for n in rng.integers(1, 10_000_000, size=n_rows)]
    name_dest = [
        f"{'M' if t == 'PAYMENT' else 'C'}{n:010d}"
        for t, n in zip(tx_types, rng.integers(1, 10_000_000, size=n_rows))
    ]

    return pd.DataFrame(
        {
            "step": steps,
            "type": tx_types,
            "amount": amount,
            "nameOrig": name_orig,
            "oldbalanceOrg": oldbalance_org,
            "newbalanceOrig": newbalance_org,
            "nameDest": name_dest,
            "oldbalanceDest": oldbalance_dest,
            "newbalanceDest": newbalance_dest,
            "isFraud": is_fraud,
            "isFlaggedFraud": is_flagged,
        }
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a synthetic PaySim-schema CSV when real data is unavailable."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Destination CSV path.")
    parser.add_argument("--rows", type=int, default=100_000, help="Number of rows to generate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing CSV file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(
            f"{args.output} already exists. Pass --overwrite if you intentionally want to replace it."
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_paysim(n_rows=args.rows, seed=args.seed)
    df.to_csv(args.output, index=False)
    print(
        f"Generated synthetic PaySim dataset at {args.output} "
        f"({len(df):,} rows, {int(df['isFraud'].sum()):,} fraudulent)."
    )


if __name__ == "__main__":
    main()
