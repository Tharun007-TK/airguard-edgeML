"""
visualize_trends.py
-------------------
Loads the Dalton dataset, plots PM2.5 / Temperature / Humidity over time with
a moving-average overlay, and saves each figure as a PNG.

Output directory: d:/Projects/AQI/figures/
"""

import os
import glob
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# ── Configuration ─────────────────────────────────────────────────────────────
DATA_ROOT   = r"d:\Projects\AQI\dalton-dataset-files\Data"
OUTPUT_DIR  = r"d:\Projects\AQI\figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Moving-average window (seconds → rows at ~1 Hz)
MA_SHORT = 60        # 1-minute  moving average
MA_LONG  = 600       # 10-minute moving average

# Downsample for plotting (every N rows) to keep figures readable
PLOT_DOWNSAMPLE = 10

# Dalton column → friendly name
COL_MAP = {
    "ts"     : "timestamp",
    "T"      : "temperature",
    "H"      : "humidity",
    "PMS2_5" : "pm25",
}

PLOT_CONFIG = {
    "pm25": {
        "label"     : "PM2.5 (µg/m³)",
        "color"     : "#E05C5C",
        "ma_short"  : "#C0392B",
        "ma_long"   : "#7B241C",
        "threshold" : 60,          # WHO threshold line
        "th_label"  : "60 µg/m³ threshold",
        "filename"  : "pm25_trend.png",
        "title"     : "PM2.5 Concentration Over Time",
    },
    "temperature": {
        "label"     : "Temperature (°C)",
        "color"     : "#5B9BD5",
        "ma_short"  : "#2E75B6",
        "ma_long"   : "#1A4472",
        "threshold" : None,
        "filename"  : "temperature_trend.png",
        "title"     : "Temperature Over Time",
    },
    "humidity": {
        "label"     : "Relative Humidity (%)",
        "color"     : "#70AD47",
        "ma_short"  : "#375623",
        "ma_long"   : "#1E3A13",
        "threshold" : None,
        "filename"  : "humidity_trend.png",
        "title"     : "Relative Humidity Over Time",
    },
}


# ── Load Dataset ──────────────────────────────────────────────────────────────
def load_dalton(data_root: str) -> pd.DataFrame:
    csv_files = glob.glob(os.path.join(data_root, "**", "*.csv"), recursive=True)
    print(f"Found {len(csv_files)} CSV files — loading …")

    frames = []
    for i, fpath in enumerate(csv_files, 1):
        try:
            df_tmp = pd.read_csv(fpath, low_memory=False)
            rename = {k: v for k, v in COL_MAP.items() if k in df_tmp.columns}
            df_tmp = df_tmp.rename(columns=rename)
            keep   = [v for v in COL_MAP.values() if v in df_tmp.columns]
            # tag each row with source file so per-site plots are possible later
            df_tmp["site"] = os.path.basename(os.path.dirname(fpath))
            frames.append(df_tmp[keep + ["site"]])
            if i % 20 == 0:
                print(f"  … loaded {i}/{len(csv_files)}")
        except Exception as exc:
            print(f"  Skipped {fpath}: {exc}")

    df = pd.concat(frames, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    # Coerce numeric columns
    for col in ["pm25", "temperature", "humidity"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    print(f"\nLoaded {len(df):,} rows  |  "
          f"{df['timestamp'].min().date()} → {df['timestamp'].max().date()}")
    return df


# ── Compute moving averages ───────────────────────────────────────────────────
def add_moving_averages(df: pd.DataFrame, col: str) -> pd.DataFrame:
    df[f"{col}_ma_short"] = (
        df[col].rolling(window=MA_SHORT, min_periods=1, center=True).mean()
    )
    df[f"{col}_ma_long"] = (
        df[col].rolling(window=MA_LONG, min_periods=1, center=True).mean()
    )
    return df


# ── Plot single metric ────────────────────────────────────────────────────────
def plot_metric(df: pd.DataFrame, col: str, cfg: dict, output_dir: str) -> None:
    if col not in df.columns:
        print(f"  Column '{col}' not found — skipping.")
        return

    df = add_moving_averages(df.copy(), col)

    # Downsample raw data for scatter/line (too dense otherwise)
    ds = df.iloc[::PLOT_DOWNSAMPLE]

    fig, ax = plt.subplots(figsize=(16, 5))
    fig.patch.set_facecolor("#F9F9F9")
    ax.set_facecolor("#F4F4F4")

    # Raw signal (thin, semi-transparent)
    ax.plot(
        ds["timestamp"], ds[col],
        color=cfg["color"], alpha=0.25, linewidth=0.4,
        label=f"Raw {cfg['label']}",
        zorder=1,
    )

    # Short MA
    ax.plot(
        df["timestamp"], df[f"{col}_ma_short"],
        color=cfg["ma_short"], linewidth=1.2, alpha=0.85,
        label=f"{MA_SHORT}s moving avg",
        zorder=2,
    )

    # Long MA (bold)
    ax.plot(
        df["timestamp"], df[f"{col}_ma_long"],
        color=cfg["ma_long"], linewidth=2.2,
        label=f"{MA_LONG}s moving avg ({MA_LONG//60} min)",
        zorder=3,
    )

    # Optional threshold line
    if cfg.get("threshold") is not None:
        ax.axhline(
            cfg["threshold"], color="crimson",
            linestyle="--", linewidth=1.5, alpha=0.8,
            label=cfg.get("th_label", f"Threshold {cfg['threshold']}"),
            zorder=4,
        )

    # Axes formatting
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=10))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=25, ha="right", fontsize=9)

    ax.set_title(cfg["title"], fontsize=15, fontweight="bold", pad=12)
    ax.set_xlabel("Time", fontsize=11)
    ax.set_ylabel(cfg["label"], fontsize=11)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.85)

    # Light grid
    ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.6, color="white")
    ax.set_axisbelow(True)

    # Stats annotation
    valid = df[col].dropna()
    stats_text = (
        f"n={len(valid):,}   "
        f"min={valid.min():.1f}   "
        f"max={valid.max():.1f}   "
        f"mean={valid.mean():.1f}   "
        f"std={valid.std():.1f}"
    )
    ax.annotate(
        stats_text, xy=(0.01, 0.97), xycoords="axes fraction",
        fontsize=8, va="top", color="#333333",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.7),
    )

    plt.tight_layout()
    out_path = os.path.join(output_dir, cfg["filename"])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out_path}")


# ── Combined overview plot ────────────────────────────────────────────────────
def plot_combined(df: pd.DataFrame, output_dir: str) -> None:
    metrics = [
        ("pm25",        PLOT_CONFIG["pm25"]),
        ("temperature", PLOT_CONFIG["temperature"]),
        ("humidity",    PLOT_CONFIG["humidity"]),
    ]
    metrics = [(col, cfg) for col, cfg in metrics if col in df.columns]

    nrows = len(metrics)
    fig, axes = plt.subplots(nrows, 1, figsize=(16, 4 * nrows), sharex=True)
    if nrows == 1:
        axes = [axes]

    fig.patch.set_facecolor("#F9F9F9")
    fig.suptitle("Dalton Dataset — Sensor Trends Overview", fontsize=16,
                 fontweight="bold", y=1.01)

    for ax, (col, cfg) in zip(axes, metrics):
        df_c = add_moving_averages(df[[col, "timestamp"]].copy(), col)
        ds   = df_c.iloc[::PLOT_DOWNSAMPLE]

        ax.set_facecolor("#F4F4F4")
        ax.plot(ds["timestamp"], ds[col],
                color=cfg["color"], alpha=0.2, linewidth=0.4, label="Raw")
        ax.plot(df_c["timestamp"], df_c[f"{col}_ma_short"],
                color=cfg["ma_short"], linewidth=1.0, alpha=0.8,
                label=f"{MA_SHORT}s MA")
        ax.plot(df_c["timestamp"], df_c[f"{col}_ma_long"],
                color=cfg["ma_long"], linewidth=2.0,
                label=f"{MA_LONG}s MA")

        if cfg.get("threshold"):
            ax.axhline(cfg["threshold"], color="crimson",
                       linestyle="--", linewidth=1.2, alpha=0.75,
                       label=cfg.get("th_label"))

        ax.set_ylabel(cfg["label"], fontsize=10)
        ax.legend(loc="upper right", fontsize=8, framealpha=0.85)
        ax.yaxis.grid(True, linestyle="--", linewidth=0.4, alpha=0.5, color="white")
        ax.set_axisbelow(True)

    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    axes[-1].xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=10))
    plt.setp(axes[-1].xaxis.get_majorticklabels(), rotation=25, ha="right", fontsize=9)
    axes[-1].set_xlabel("Time", fontsize=11)

    plt.tight_layout()
    out_path = os.path.join(output_dir, "combined_trends.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out_path}")


# ── Entry point ───────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Dalton Dataset — Trend Visualisation")
    print("=" * 60)

    df = load_dalton(DATA_ROOT)

    print("\nGenerating individual plots …")
    for col, cfg in PLOT_CONFIG.items():
        plot_metric(df, col, cfg, OUTPUT_DIR)

    print("\nGenerating combined overview plot …")
    plot_combined(df, OUTPUT_DIR)

    print("\nDone.  All figures saved to:", OUTPUT_DIR)
    print("=" * 60)


if __name__ == "__main__":
    main()
