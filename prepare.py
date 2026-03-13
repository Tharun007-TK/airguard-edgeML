"""
AirGuard-EdgeML autoresearch prepare.py
Fixed file — agent must NOT modify this.
Handles data loading, windowing, scaling, and evaluation.
Windows-compatible (Python 3.11, TensorFlow 2.20.0)
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

# ---------------------------------------------------------------------------
# Fixed constants — do not change
# ---------------------------------------------------------------------------

DATA_ROOT         = r"D:\Projects\AQI\dalton-dataset-files\Data"
CACHE_DIR         = os.path.join(os.path.expanduser("~"), ".cache", "airguard_autoresearch")

PM25_THRESHOLD    = 60          # µg/m³ — binary label boundary
FORECAST_STEPS    = 600         # rows ahead to predict (~10 min at 1 Hz)
MAX_ROWS_GLOBAL   = 3_000_000   # cap on combined rows before windowing
MAX_ROWS_PER_FILE = 100_000     # per-CSV cap
SUBSAMPLE_ROWS    = 1_000_000   # stratified subsample before windowing
VAL_FRACTION      = 0.2         # 80/20 train/val split (time-ordered, no leakage)
RANDOM_SEED       = 42

TIME_BUDGET       = 120         # seconds — fixed training budget for agent


# ---------------------------------------------------------------------------
# Data loading and preprocessing (fixed pipeline)
# ---------------------------------------------------------------------------

def load_raw_data():
    """Load and merge all CSVs from DATA_ROOT. Returns a single DataFrame."""
    all_dfs = []
    total_rows = 0
    data_path = Path(DATA_ROOT)

    csv_files = sorted(data_path.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {DATA_ROOT}")

    for csv_file in csv_files:
        if total_rows >= MAX_ROWS_GLOBAL:
            break
        try:
            df = pd.read_csv(csv_file, nrows=MAX_ROWS_PER_FILE)
            rename_map = {
                'ts': 'timestamp', 'T': 'temperature', 'H': 'humidity',
                'PMS2_5': 'pm25', 'PMS10': 'pm10', 'CO2': 'co2', 'VoC': 'voc'
            }
            df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
            df = df.dropna(subset=['pm25'])
            df = df.astype({c: 'float32' for c in df.select_dtypes('number').columns})
            all_dfs.append(df)
            total_rows += len(df)
        except Exception:
            continue

    if not all_dfs:
        raise ValueError("No valid data loaded from DATA_ROOT.")

    merged = pd.concat(all_dfs, ignore_index=True)
    print(f"Loaded {len(merged):,} rows from {len(all_dfs)} CSV files.")
    return merged


def make_windows(data_array, labels, window_size):
    """Sliding window: returns X (N, window_size*F) and y (N,)."""
    N, F = data_array.shape
    max_i = N - window_size - FORECAST_STEPS
    if max_i <= 0:
        raise ValueError(
            f"Not enough rows ({N}) for window_size={window_size} + FORECAST_STEPS={FORECAST_STEPS}"
        )

    X = np.lib.stride_tricks.sliding_window_view(
        data_array[:max_i + window_size], (window_size, F)
    )[:max_i].reshape(max_i, -1)
    y = labels[window_size: window_size + max_i]
    return X.astype(np.float32), y.astype(np.int32)


def prepare_dataset(feature_cols, window_size):
    """
    Full pipeline: load → feature select → label → window → scale → split.
    Returns: X_train, X_val, y_train, y_val, scaler, input_dim
    """
    os.makedirs(CACHE_DIR, exist_ok=True)

    df = load_raw_data()

    # Keep only requested features that exist in the data
    available = [c for c in feature_cols if c in df.columns]
    if not available:
        raise ValueError(f"None of requested features {feature_cols} found in data.")
    print(f"Using features: {available}")

    selected_cols = list(dict.fromkeys(available + ['pm25']))
    df = df[selected_cols].dropna()

    # Labels MUST be created before subsampling (time-ordered shift)
    pm25_future = df['pm25'].shift(-FORECAST_STEPS)
    labels = (pm25_future > PM25_THRESHOLD).astype(int).values

    # Feature array
    data_array = df[available].values.astype(np.float32)

    # NOW subsample — after labels are created, subsample indices together
    if len(data_array) > SUBSAMPLE_ROWS:
        rng = np.random.default_rng(RANDOM_SEED)
        # Sample contiguous indices to preserve local time ordering
        idx = np.sort(rng.choice(len(data_array) - FORECAST_STEPS,
                                 size=SUBSAMPLE_ROWS, replace=False))
        data_array = data_array[idx]
        labels = labels[idx]

    # Sliding window
    X, y = make_windows(data_array, labels, window_size)
    print(f"Windows created: {X.shape}")

    # Train/val split (time-ordered — no shuffle to avoid leakage)
    split = int(len(X) * (1 - VAL_FRACTION))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    # Fit scaler on train only
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val   = scaler.transform(X_val).astype(np.float32)

    return X_train, X_val, y_train, y_val, scaler, X_train.shape[1]


# ---------------------------------------------------------------------------
# Evaluation — fixed metric, agent cannot change this
# ---------------------------------------------------------------------------

def evaluate_f1(model, X_val, y_val):
    """Returns macro F1 on validation set. This is the single optimization metric."""
    y_pred_prob = model.predict(X_val, verbose=0).flatten()
    y_pred = (y_pred_prob > 0.5).astype(int)
    return f1_score(y_val, y_pred, average='macro')


# ---------------------------------------------------------------------------
# Standalone verify
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Verifying data pipeline...")
    # Import defaults from train.py to verify end-to-end
    import importlib.util, sys
    spec = importlib.util.spec_from_file_location("train", "train.py")
    train_mod = importlib.util.load_from_spec(spec) if hasattr(importlib.util, 'load_from_spec') else None

    # Fallback: just use defaults
    FEATURE_COLS = ['temperature', 'humidity', 'pm25']
    WINDOW_SIZE  = 20

    X_train, X_val, y_train, y_val, scaler, input_dim = prepare_dataset(FEATURE_COLS, WINDOW_SIZE)
    print(f"X_train : {X_train.shape}")
    print(f"X_val   : {X_val.shape}")
    print(f"y_val positive ratio: {y_val.mean():.3f}")
    print(f"Input dim: {input_dim}")
    print("Data pipeline OK.")