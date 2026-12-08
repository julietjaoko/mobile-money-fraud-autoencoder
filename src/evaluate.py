"""Evaluate the trained Autoencoder, select a cost-optimal threshold, and export plots.

Key methodological discipline:
- Decision threshold is optimized STRICTLY on validation data using a financial
  cost matrix, then frozen and evaluated once on the chronologically held-out test set.
- Both PR-AUC (primary metric under severe class imbalance) and ROC-AUC are reported.

Usage:
    python -m src.evaluate
    python -m src.evaluate --sample_rows 500000 --cost_fp 15 --cost_fn 500
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # Headless backend for CLI / CI environments
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

import keras

from src.model import compute_reconstruction_errors
from src.preprocess import DEFAULT_DATA_PATH, describe_split, prepare_datasets

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"


@dataclass(frozen=True)
class FinancialCostMatrix:
    """Per-transaction financial cost assumptions (in USD or local currency units).

    - cost_fp: Investigation cost + customer friction from a false fraud alert.
    - cost_fn: Direct financial loss from a missed fraudulent transaction.
    - cost_tp: Verification cost incurred when correctly flagging a fraud (default 0).
    """

    cost_fp: float = 15.0
    cost_fn: float = 500.0
    cost_tp: float = 0.0


@dataclass(frozen=True)
class SplitMetrics:
    """Discrimination, classification, and financial-cost metrics for a dataset split."""

    pr_auc: float
    roc_auc: float
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int
    tn: int
    expected_cost: float
    baseline_no_model_cost: float
    cost_reduction_pct: float


def find_optimal_threshold(
    y_true: np.ndarray,
    errors: np.ndarray,
    cost_matrix: FinancialCostMatrix,
    n_candidates: int = 2000,
) -> float:
    """Find the MSE threshold minimizing total financial cost on validation data.

    Uses sorted binary search (`np.searchsorted`) over candidate thresholds so
    evaluation stays O((N + K) log N) even on millions of PaySim rows.
    """
    y_bin = np.asarray(y_true, dtype=np.int8)
    scores = np.asarray(errors, dtype=np.float64)

    legit_sorted = np.sort(scores[y_bin == 0])
    fraud_sorted = np.sort(scores[y_bin == 1])

    if len(fraud_sorted) == 0 or len(legit_sorted) == 0:
        raise ValueError("Validation set must contain both legitimate and fraudulent rows.")

    # Candidate grid spans dense quantiles of all errors plus all fraud-region quantiles
    q_grid = np.linspace(0.0, 1.0, n_candidates)
    candidates = np.unique(
        np.concatenate(
            [
                np.quantile(scores, q_grid),
                np.quantile(fraud_sorted, np.linspace(0.0, 1.0, min(500, len(fraud_sorted)))),
                np.array([float(np.max(scores)) + 1e-9]),
            ]
        )
    )

    n_legit = len(legit_sorted)
    n_fraud = len(fraud_sorted)

    fp = n_legit - np.searchsorted(legit_sorted, candidates, side="left")
    fn = np.searchsorted(fraud_sorted, candidates, side="left")
    tp = n_fraud - fn

    total_costs = (
        fp * cost_matrix.cost_fp + fn * cost_matrix.cost_fn + tp * cost_matrix.cost_tp
    )
    best_idx = int(np.argmin(total_costs))
    return float(candidates[best_idx])


def compute_split_metrics(
    y_true: np.ndarray,
    errors: np.ndarray,
    threshold: float,
    cost_matrix: FinancialCostMatrix,
) -> SplitMetrics:
    """Compute PR-AUC, ROC-AUC, confusion matrix, and cost metrics at `threshold`."""
    y_bin = np.asarray(y_true, dtype=np.int8)
    scores = np.asarray(errors, dtype=np.float64)
    preds = (scores >= threshold).astype(np.int8)

    pr_auc = float(average_precision_score(y_bin, scores))
    roc_auc = float(roc_auc_score(y_bin, scores))

    tp = int(np.sum((preds == 1) & (y_bin == 1)))
    fp = int(np.sum((preds == 1) & (y_bin == 0)))
    fn = int(np.sum((preds == 0) & (y_bin == 1)))
    tn = int(np.sum((preds == 0) & (y_bin == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    expected_cost = float(
        fp * cost_matrix.cost_fp + fn * cost_matrix.cost_fn + tp * cost_matrix.cost_tp
    )
    baseline_cost = float(np.sum(y_bin == 1) * cost_matrix.cost_fn)
    cost_reduction_pct = (
        100.0 * (baseline_cost - expected_cost) / baseline_cost if baseline_cost > 0 else 0.0
    )

    return SplitMetrics(
        pr_auc=pr_auc,
        roc_auc=roc_auc,
        precision=precision,
        recall=recall,
        f1=f1,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        expected_cost=expected_cost,
        baseline_no_model_cost=baseline_cost,
        cost_reduction_pct=cost_reduction_pct,
    )


def plot_precision_recall(
    y_val: np.ndarray,
    val_errors: np.ndarray,
    y_test: np.ndarray,
    test_errors: np.ndarray,
    val_metrics: SplitMetrics,
    test_metrics: SplitMetrics,
    output_path: Path,
) -> None:
    """Export Precision-Recall curves for validation and test splits with operating point."""
    val_prec, val_rec, _ = precision_recall_curve(y_val, val_errors)
    test_prec, test_rec, _ = precision_recall_curve(y_test, test_errors)
    prevalence = float(np.mean(y_test))

    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=150)
    ax.plot(
        val_rec,
        val_prec,
        label=f"Validation (PR-AUC = {val_metrics.pr_auc:.4f})",
        color="#2563eb",
        linewidth=1.8,
        alpha=0.85,
    )
    ax.plot(
        test_rec,
        test_prec,
        label=f"Test (PR-AUC = {test_metrics.pr_auc:.4f})",
        color="#059669",
        linewidth=2.0,
    )
    ax.scatter(
        [test_metrics.recall],
        [test_metrics.precision],
        color="#dc2626",
        s=70,
        zorder=5,
        label=(
            f"Test @ Cost-Optimal Threshold "
            f"(P={test_metrics.precision:.2f}, R={test_metrics.recall:.2f})"
        ),
    )
    ax.axhline(
        prevalence,
        color="#6b7280",
        linestyle="--",
        linewidth=1.2,
        label=f"Random Baseline (prevalence = {prevalence:.4f})",
    )

    ax.set_title("Precision-Recall Curve — PaySim Autoencoder Fraud Detection", fontsize=12)
    ax.set_xlabel("Recall (Fraud Capture Rate)", fontsize=11)
    ax.set_ylabel("Precision (Alert Accuracy)", fontsize=11)
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best", frameon=True, fontsize=9.5)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def plot_reconstruction_error_distribution(
    y_test: np.ndarray,
    test_errors: np.ndarray,
    threshold: float,
    output_path: Path,
) -> None:
    """Export log-scale MSE reconstruction error distributions for Legit vs Fraud."""
    eps = 1e-12
    legit_log = np.log10(np.maximum(test_errors[y_test == 0], eps))
    fraud_log = np.log10(np.maximum(test_errors[y_test == 1], eps))
    thresh_log = float(np.log10(max(threshold, eps)))

    # Clip plotting bounds to [0.1%, 99.9%] so extreme single points do not squash bins
    all_log = np.concatenate([legit_log, fraud_log])
    low, high = np.quantile(all_log, [0.001, 0.999])
    bins = np.linspace(low, high, 80)

    fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=150)
    ax.hist(
        legit_log,
        bins=bins,
        density=True,
        alpha=0.55,
        color="#2563eb",
        label=f"Legitimate (n={len(legit_log):,})",
    )
    ax.hist(
        fraud_log,
        bins=bins,
        density=True,
        alpha=0.65,
        color="#dc2626",
        label=f"Fraud (n={len(fraud_log):,})",
    )
    ax.axvline(
        thresh_log,
        color="#111827",
        linestyle="--",
        linewidth=2.0,
        label=f"Optimal Threshold = {threshold:.5f} (log10 = {thresh_log:.2f})",
    )

    ax.set_title("Test Set Reconstruction Error Distribution (Log10 MSE)", fontsize=12)
    ax.set_xlabel("log10(MSE Reconstruction Error)", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best", frameon=True, fontsize=9.5)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate trained Autoencoder and select cost-optimal threshold."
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
        help="Row cap matching training (if omitted, inherits from train_metadata.json when present).",
    )
    parser.add_argument(
        "--artifacts_dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help="Directory containing autoencoder.keras and scaler.joblib.",
    )
    parser.add_argument(
        "--reports_dir",
        type=Path,
        default=DEFAULT_REPORTS_DIR,
        help="Directory where plots are exported.",
    )
    parser.add_argument("--cost_fp", type=float, default=15.0, help="Cost per false positive alert.")
    parser.add_argument("--cost_fn", type=float, default=500.0, help="Cost per missed fraud (FN).")
    parser.add_argument("--cost_tp", type=float, default=0.0, help="Cost per true positive review.")
    parser.add_argument("--batch_size", type=int, default=4096, help="Inference batch size.")
    return parser.parse_args()


def _resolve_sample_rows(cli_sample_rows: int | None, artifacts_dir: Path) -> int | None:
    """Use CLI --sample_rows if explicitly provided; otherwise mirror train_metadata.json."""
    if cli_sample_rows is not None:
        return cli_sample_rows
    meta_path = artifacts_dir / "train_metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return meta.get("sample_rows")
    return None


def evaluate(args: argparse.Namespace) -> None:
    model_path = args.artifacts_dir / "autoencoder.keras"
    scaler_path = args.artifacts_dir / "scaler.joblib"

    if not model_path.exists() or not scaler_path.exists():
        raise FileNotFoundError(
            f"Trained artifacts not found in '{args.artifacts_dir}'. "
            "Run `python -m src.train` first."
        )

    model = keras.models.load_model(model_path)
    scaler = joblib.load(scaler_path)

    sample_rows = _resolve_sample_rows(args.sample_rows, args.artifacts_dir)
    print(f"Preparing validation & test splits (sample_rows={sample_rows})...")
    data = prepare_datasets(csv_path=args.data_path, sample_rows=sample_rows, scaler=scaler)
    print(describe_split(data.metadata))

    val_errors = compute_reconstruction_errors(model, data.X_val, batch_size=args.batch_size)
    test_errors = compute_reconstruction_errors(model, data.X_test, batch_size=args.batch_size)

    cost_matrix = FinancialCostMatrix(
        cost_fp=args.cost_fp,
        cost_fn=args.cost_fn,
        cost_tp=args.cost_tp,
    )

    # Optimize threshold STRICTLY on validation data, never on test data
    optimal_threshold = find_optimal_threshold(data.y_val, val_errors, cost_matrix)

    val_metrics = compute_split_metrics(data.y_val, val_errors, optimal_threshold, cost_matrix)
    test_metrics = compute_split_metrics(data.y_test, test_errors, optimal_threshold, cost_matrix)

    threshold_payload = {
        "threshold": optimal_threshold,
        "metric": "mse_reconstruction_error",
        "cost_matrix": asdict(cost_matrix),
        "validation_metrics": asdict(val_metrics),
        "test_metrics": asdict(test_metrics),
    }

    threshold_path = args.artifacts_dir / "threshold.json"
    threshold_path.write_text(json.dumps(threshold_payload, indent=2), encoding="utf-8")

    pr_plot_path = args.reports_dir / "precision_recall_curve.png"
    dist_plot_path = args.reports_dir / "reconstruction_error_distribution.png"
    plot_precision_recall(
        data.y_val, val_errors, data.y_test, test_errors, val_metrics, test_metrics, pr_plot_path
    )
    plot_reconstruction_error_distribution(
        data.y_test, test_errors, optimal_threshold, dist_plot_path
    )

    print("\n" + "=" * 68)
    print(f"Optimal Decision Threshold (val cost-minimizing): {optimal_threshold:.6f}")
    print(
        f"Cost Matrix: FP=${cost_matrix.cost_fp:.2f} | "
        f"FN=${cost_matrix.cost_fn:.2f} | TP=${cost_matrix.cost_tp:.2f}"
    )
    print("-" * 68)
    for split_name, m in [("Validation", val_metrics), ("Test      ", test_metrics)]:
        print(
            f"{split_name} | PR-AUC: {m.pr_auc:.4f} | ROC-AUC: {m.roc_auc:.4f} | "
            f"P: {m.precision:.4f} | R: {m.recall:.4f} | F1: {m.f1:.4f}"
        )
        print(
            f"           | TP={m.tp:,} FP={m.fp:,} FN={m.fn:,} TN={m.tn:,} | "
            f"Cost=${m.expected_cost:,.2f} (saves {m.cost_reduction_pct:.1f}% vs no-model)"
        )
    print("=" * 68)
    print(f"Saved threshold: {threshold_path}")
    print(f"Saved PR plot:   {pr_plot_path}")
    print(f"Saved MSE plot:  {dist_plot_path}")


def main() -> None:
    args = parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
