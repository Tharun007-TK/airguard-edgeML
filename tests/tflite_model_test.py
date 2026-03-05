"""
tflite_model_test.py — AirGuard EdgeML
Simulates realistic indoor air quality sensor readings for TFLite inference testing.
Each run generates fresh randomized data within real-world sensor ranges.
"""

import numpy as np
import tensorflow as tf
import json
import time
import os

# ── Model & scaler paths ────────────────────────────────────────────────────
MODEL_PATH  = "./model_output/model_float32.tflite"
SCALER_PATH = "./model_output/scaler_params.json"

# ── Realistic indoor sensor ranges (based on Dalton dataset) ────────────────
SENSOR_RANGES = {
    "temperature": (18.0, 35.0),   # °C  — typical indoor range
    "humidity":    (30.0, 80.0),   # %RH
    "pm25":        (5.0,  120.0),  # µg/m³ — includes spike territory
    "voc":         (50.0, 600.0),  # ppb
}

# ── Scenario presets — pick one or use RANDOM (default) ─────────────────────
# Override SCENARIO to test specific conditions:
#   "clean"     → low PM2.5, normal temp/humidity
#   "spike"     → PM2.5 ramping toward threshold (simulates an event)
#   "stuffy"    → high CO2-proxy, elevated humidity
#   "random"    → fully random within realistic bounds (default)
SCENARIO = "random"

PM25_THRESHOLD = 60.0
WINDOW_SIZE    = 20


def load_scaler(path: str) -> dict | None:
    """Load scaler params if available, else return None."""
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    print(f"[WARN] scaler_params.json not found at {path}. Skipping normalization.")
    return None


def simulate_window(scenario: str, window_size: int, feature_cols: list) -> np.ndarray:
    """
    Generate a (window_size, n_features) array of realistic sensor readings.
    Each timestep is slightly correlated with the previous (random walk),
    so the window looks like a real 20-second sensor sequence, not pure white noise.
    """
    n_features = len(feature_cols)
    window = np.zeros((window_size, n_features), dtype=np.float32)

    # Seed starting values per scenario
    if scenario == "clean":
        starts = {"temperature": 22.0, "humidity": 45.0, "pm25": 10.0, "voc": 80.0}
        noise_scale = {"temperature": 0.3, "humidity": 0.5, "pm25": 1.5, "voc": 10.0}
    elif scenario == "spike":
        starts = {"temperature": 26.0, "humidity": 55.0, "pm25": 40.0, "voc": 200.0}
        noise_scale = {"temperature": 0.2, "humidity": 0.4, "pm25": 3.5, "voc": 20.0}
        # PM2.5 will trend upward toward/past threshold
    elif scenario == "stuffy":
        starts = {"temperature": 30.0, "humidity": 70.0, "pm25": 30.0, "voc": 400.0}
        noise_scale = {"temperature": 0.2, "humidity": 1.0, "pm25": 2.0, "voc": 30.0}
    else:  # random — sample a random starting point within realistic bounds
        starts = {feat: float(np.random.uniform(*SENSOR_RANGES[feat])) for feat in SENSOR_RANGES}
        noise_scale = {"temperature": 0.4, "humidity": 0.8, "pm25": 2.5, "voc": 20.0}

    for t in range(window_size):
        for i, feat in enumerate(feature_cols):
            lo, hi = SENSOR_RANGES[feat]
            if t == 0:
                window[t, i] = starts[feat]
            else:
                drift = 0.0
                if scenario == "spike" and feat == "pm25":
                    drift = np.random.uniform(1.5, 4.0)  # upward PM2.5 trend
                step = window[t-1, i] + np.random.normal(drift, noise_scale[feat])
                window[t, i] = float(np.clip(step, lo, hi))

    return window


def normalize(window: np.ndarray, scaler: dict) -> np.ndarray:
    """Apply z-score normalization using scaler_params.json."""
    mean  = np.array(scaler["mean"],  dtype=np.float32)
    scale = np.array(scaler["scale"], dtype=np.float32)
    return (window - mean) / scale


def interpret_output(prob: float, threshold: float = 0.5) -> str:
    risk = "🔴 HIGH RISK" if prob > threshold else "🟢 LOW RISK"
    return f"{risk} — P(PM2.5 > {PM25_THRESHOLD} µg/m³ in ~10 min) = {prob:.4f}"


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  AirGuard EdgeML — TFLite Inference Test")
    print(f"  Scenario: {SCENARIO.upper()}")
    print("=" * 55)

    # Load TFLite model
    interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()

    input_details  = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    input_shape = input_details[0]["shape"]   # e.g. [1, 60] or [1, 80]
    input_dtype = input_details[0]["dtype"]

    print(f"\nModel input shape : {input_shape}")
    print(f"Model input dtype : {input_dtype}")
    print(f"Model output shape: {output_details[0]['shape']}")

    # Infer feature columns from input dim
    input_dim   = input_shape[1]
    n_features  = input_dim // WINDOW_SIZE     # 60→3 features, 80→4 features
    all_features = ["temperature", "humidity", "pm25", "voc"]
    feature_cols = all_features[:n_features]

    print(f"\nDetected features : {feature_cols}")
    print(f"Window size       : {WINDOW_SIZE} timesteps\n")

    # Load scaler (optional but recommended)
    scaler = load_scaler(SCALER_PATH)

    # Simulate realistic sensor window
    window = simulate_window(SCENARIO, WINDOW_SIZE, feature_cols)

    print("Simulated sensor readings (last 5 of 20 timesteps):")
    header = "  t  | " + " | ".join(f"{f:>11}" for f in feature_cols)
    print(header)
    print("-" * len(header))
    for t in range(WINDOW_SIZE - 5, WINDOW_SIZE):
        row = f"  {t:<2} | " + " | ".join(f"{window[t, i]:>11.2f}" for i in range(n_features))
        print(row)

    # Normalize if scaler available
    if scaler:
        window_norm = normalize(window, scaler)
        print("\n[INFO] Normalization applied via scaler_params.json")
    else:
        window_norm = window
        print("\n[WARN] Running without normalization — predictions may be unreliable.")

    # Flatten and reshape to [1, input_dim]
    model_input = window_norm.flatten().reshape(1, input_dim).astype(np.float32)

    # Run inference
    interpreter.set_tensor(input_details[0]["index"], model_input)

    start = time.perf_counter()
    interpreter.invoke()
    elapsed_ms = (time.perf_counter() - start) * 1000

    output = interpreter.get_tensor(output_details[0]["index"])
    prob   = float(output[0][0])

    print(f"\n{'─'*55}")
    print(f"  {interpret_output(prob)}")
    print(f"  Inference time : {elapsed_ms:.3f} ms")
    print(f"{'─'*55}\n")

    # Summary of simulated values
    print("Simulated window stats:")
    for i, feat in enumerate(feature_cols):
        vals = window[:, i]
        print(f"  {feat:<12}: min={vals.min():.2f}  max={vals.max():.2f}  mean={vals.mean():.2f}")


if __name__ == "__main__":
    np.random.seed(None)   # ensure different output on every run
    main()