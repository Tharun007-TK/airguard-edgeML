# AirGuard-EdgeML Autoresearch Program

## Objective
Maximize `val_f1_macro` on the PM2.5 spike prediction task (binary classification).
Training must complete within **120 seconds wall clock**.
Model must stay deployable on ESP32-S3 — keep total params under **50,000**.

## The single metric
`val_f1_macro` — macro-averaged F1 on the held-out validation set.
Higher is better. Baseline: **0.8648**

## What you can modify
Only `train.py`. Specifically:
- `FEATURE_COLS` — try adding 'co2', 'voc', 'pm10'
- `WINDOW_SIZE` — try 10, 30, 40, 60
- `HIDDEN_LAYERS` — add/remove layers, change units (keep params < 50K)
- `LEARNING_RATE` — try 1e-2, 5e-4, 1e-4
- `BATCH_SIZE` — try 256, 1024, 2048
- `DROPOUT_RATE` — try 0.1, 0.2, 0.3
- `USE_BATCH_NORM` — try True
- `USE_CLASS_WEIGHTS` — try False
- `build_model()` — restructure architecture freely
- Training callbacks and strategy

## What you must NOT modify
- `prepare.py` — data loading, windowing, scaling, val split
- The `evaluate_f1()` call at end of `main()` — this is the fixed metric
- `PM25_THRESHOLD = 60` and `FORECAST_STEPS = 600` (in prepare.py)
- The final `=====` print block — autoresearch reads this

## Hard constraints
- Total model params must stay under 50,000
- Training must finish within 120 seconds
- No new pip dependencies

## Experiment log
Update this table after every experiment.

| # | val_f1_macro | Key changes | Notes |
|---|---|---|---|
| 0 (baseline) | 0.8648 | Dense(32,16), window=20, features=[temp,hum,pm25], BCE loss | Starting point |
| 1 | 0.926363 | +co2,voc, window=40, layers=[64,32,16] | Too many features + large window hurt |
| 2 | 0.918119 | +co2 only, window=20, layers=[64,32,16] | CO2 hurts |
| 3 | 0.915006 | Original features, window=20, layers=[64,32,16] | Wider layers alone hurt |
| 4 | 0.916266 | window=20, LR=5e-4, batch=256, layers=[32,16] | Slower LR + smaller batch hurt |
| 5 | 0.928491 | Exact original config | Confirmed baseline |
| 6 | 0.930524 | window=10, LR=5e-4, layers=[32,16] | Shorter window wins |
| 7 | 0.920894 | window=5 | Too short |
| 8 | 0.932874 | window=10, layers=[32,16,8] | Third layer helps |
| 9 | 0.894595 | window=10, layers=[32,16,8,4] | 4 layers kills it |
| 10 | 0.920793 | window=10, layers=[48,16,8] | Wider first layer hurts |
| 11 | 0.927551 | +pm10, window=10, layers=[32,16,8] | Extra feature hurts |
| 12 | 0.926921 | class_weights=False | Class weights needed |
| 13 | 0.921306 | batch_norm=True | BatchNorm hurts |
| 14 | 0.936017 | Soft F1 loss (binary positive only) | Loss alignment helps |
| 15 | **0.937911** | **Macro soft F1 loss** (both classes), window=10, layers=[32,16,8] | **Current best** |
| 16 | 0.924811 | Macro soft F1 + focal (0.7/0.3) | Focal hurts |
| 17 | 0.937650 | Macro soft F1, LR=1e-3 | Noise |
| 18 | 0.937995 | Macro soft F1, LR=1e-3, batch=512 | Noise |
| 19 | 0.937006 | Conv1D(16,k=3)+GlobalMaxPool + Dense head | Temporal conv no benefit |

## What has NOT worked
- Any extra features (co2, voc, pm10) — all hurt
- Wider or deeper layers beyond [32,16,8] — hurt
- Window != 10 — both larger and smaller hurt
- BatchNorm, focal loss, Conv1D — all hurt
- Class weights off — hurts
- LR and batch tuning — noise at current plateau

## Ideas to try next
- **Label smoothing** (0.05): prevents overconfident predictions near boundary
- **Multi-run average**: run best config 3-5x, report mean to separate signal from seed variance
- **BCE + macro soft F1 combined (0.5/0.5)**: BCE improves gradient flow early, F1 aligns late
- **Dropout 0.1**: may reduce slight overfitting at the plateau