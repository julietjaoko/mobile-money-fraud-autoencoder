# Mobile Money Fraud Detection — TensorFlow/Keras Autoencoder

Production-grade anomaly detection pipeline for mobile money transactions on the **PaySim** dataset. A symmetric undercomplete Autoencoder is trained strictly on legitimate (`isFraud == 0`) transactions so fraudulent transactions exhibit elevated Mean Squared Error (MSE) reconstruction error at inference time.

## Project Structure

```text
mobile-money-fraud-autoencoder/
├── data/
│   ├── paysim.csv                   # Place Kaggle PaySim CSV here (ignored by git)
│   └── generate_sample_data.py      # Synthetic fallback generator for offline testing
├── src/
│   ├── preprocess.py                # Filtering, chronological split, feature engineering, RobustScaler
│   ├── model.py                     # Symmetric Keras Autoencoder & tf.data.Dataset pipeline
│   ├── train.py                     # Legitimate-only training, callbacks, TensorBoard, artifact export
│   ├── evaluate.py                  # Val/Test PR-AUC & ROC-AUC, cost-matrix threshold tuning, plots
│   └── api.py                       # Minimal FastAPI /predict inference service
├── artifacts/                       # Generated: autoencoder.keras, scaler.joblib, threshold.json
├── reports/                         # Generated: PR curve & reconstruction error distribution PNGs
├── logs/tensorboard/                # Generated: TensorBoard training logs
├── requirements.txt
└── README.md
```

## Key Engineering Decisions

1. **Domain Filtering (`TRANSFER` & `CASH_OUT` only):**
   In PaySim, 100% of fraudulent activity occurs in `TRANSFER` and `CASH_OUT` transactions. Dropping `PAYMENT`, `CASH_IN`, and `DEBIT` removes ~56% irrelevant volume and sharpens the normal manifold learned by the autoencoder.
2. **Zero Data Leakage:**
   - **Chronological Split by `step`:** Partitioned along strict `step` boundaries (70% train / 15% val / 15% test by transaction volume) so no timestamp straddles two splits.
   - **Legitimate-Only Fitting:** Both `RobustScaler` and the Autoencoder are fit **strictly on `isFraud == 0` training rows**. Training callbacks (`EarlyStopping`, `ReduceLROnPlateau`) monitor validation MSE on legitimate validation rows only.
   - **Validation-Only Thresholding:** The anomaly decision threshold is calibrated strictly on validation data and evaluated once on the chronologically held-out test set.
3. **Stateless Feature Engineering (No Train-Serve Skew):**
   `src/preprocess.py` defines a single stateless feature transform shared by batch training and single-transaction API inference:
   - `orig_balance_diff = oldbalanceOrg - newbalanceOrig - amount`
   - `dest_balance_diff = newbalanceDest - oldbalanceDest - amount`
   - `amount_to_orig_ratio = amount / oldbalanceOrg` (safe `0.0` when `oldbalanceOrg == 0`)
   - `is_account_emptied = (oldbalanceOrg > 0) & (newbalanceOrig == 0)`
   - Cyclical hour encoding: `hour_sin`, `hour_cos` from `step % 24`
   - Explicit one-hot encoding: `type_TRANSFER`, `type_CASH_OUT` (avoids `pd.get_dummies` missing-column bugs during single-row serving)
   - Continuous monetary/ratio features pass through `signed_log1p` + `RobustScaler` to tame multi-order-of-magnitude skew without distorting bounded cyclical `[-1, 1]` or binary `{0, 1}` features.
4. **Symmetric Undercomplete Autoencoder:**
   `13 → 64 → 32 → 6 (bottleneck) → 32 → 64 → 13` with `BatchNormalization`, `Dropout`, L2 weight decay, linear reconstruction output, and prefetched `tf.data.Dataset` pipelines.
5. **Financial Cost-Matrix Threshold Optimization:**
   Under extreme class imbalance, PR-AUC is the primary ranking metric. Rather than picking an arbitrary percentile, `src/evaluate.py` minimizes expected financial loss (`FP * cost_fp + FN * cost_fn + TP * cost_tp`) on validation data via vectorized binary search (`np.searchsorted`).

## Quickstart

### 1. Environment Setup

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Dataset

Place the Kaggle PaySim CSV at `data/paysim.csv`. If you do not have the Kaggle file locally, generate a synthetic PaySim-schema dataset for testing:

```bash
python data/generate_sample_data.py --rows 100000
```

### 3. Train

Fast CPU iteration (500k raw rows):

```bash
python -m src.train --sample_rows 500000
```

Full PaySim dataset (~6.36M raw rows):

```bash
python -m src.train
```

Inspect training curves in TensorBoard:

```bash
tensorboard --logdir logs/tensorboard
```

Outputs: `artifacts/autoencoder.keras`, `artifacts/scaler.joblib`, `artifacts/train_metadata.json`.

### 4. Evaluate & Calibrate Threshold

```bash
python -m src.evaluate --cost_fp 15 --cost_fn 500
```

> Note: `evaluate.py` automatically inherits `--sample_rows` from `artifacts/train_metadata.json` unless overridden on the CLI.

Outputs:
- `artifacts/threshold.json`
- `reports/precision_recall_curve.png`
- `reports/reconstruction_error_distribution.png`

### 5. Serve Real-Time Predictions (FastAPI)

```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/ for the built-in scoring & diagnostics UI, or http://127.0.0.1:8000/docs for OpenAPI Swagger docs.

Example request (`curl`):

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "step": 42,
    "type": "TRANSFER",
    "amount": 181000.0,
    "oldbalanceOrg": 181000.0,
    "newbalanceOrig": 0.0,
    "oldbalanceDest": 0.0,
    "newbalanceDest": 0.0
  }'
```

Example response:

```json
{
  "anomaly_score": 1.482913,
  "threshold": 0.315402,
  "is_fraud": true
}
```
