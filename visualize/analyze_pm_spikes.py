"""
analyze_pm_spikes.py
--------------------
Detects sudden PM2.5 increases and threshold-crossing events in the Dalton
dataset, plots annotated timeseries, and prints a degradation event summary.

Output directory: d:/Projects/AQI/figures/spikes/

Detection methods
-----------------
1. Spike     – instantaneous rate-of-change exceeds SPIKE_DELTA µg/m³/s
               (computed as rolling diff over SPIKE_WINDOW samples)
2. Threshold crossing (degradation event) – a sustained period where PM2.5
               stays above PM25_THRESHOLD for at least MIN_EVENT_DURATION_S
               seconds; consecutive crossings separated by < MERGE_GAP_S
               seconds are merged into one event.
"""

import os
import glob
import warnings
warnings.filterwarnings("ignore")

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as mpatches

# ── Configuration ─────────────────────────────────────────────────────────────
DATA_ROOT  = r"d:\Projects\AQI\dalton-dataset-files\Data"
OUTPUT_DIR = r"d:\Projects\AQI\figures\spikes"
os.makedirs(OUTPUT_DIR, exist_ok=True)

PM25_THRESHOLD     = 60    # µg/m³  — WHO "Unhealthy for Sensitive Groups"
SPIKE_DELTA        = 15    # µg/m³  — minimum rise to count as a spike
SPIKE_WINDOW       = 10    # rows   — look-back window for rate-of-change
MIN_EVENT_DURATION = 60    # s      — minimum seconds above threshold
MERGE_GAP          = 120   # s      — merge two events closer than this (s)
MA_WINDOW          = 60    # rows   — moving-average window for display

# Dalton column map
COL_MAP = {
    "ts"     : "timestamp",
    "T"      : "temperature",
    "H"      : "humidity",
    "PMS2_5" : "pm25",
}


# ── Data structures ───────────────────────────────────────────────────────────
@dataclass
class DegradationEvent:
    start: pd.Timestamp
    end:   pd.Timestamp
    peak:  float
    site:  str
    duration_s: float = field(init=False)

    def __post_init__(self):
        self.duration_s = (self.end - self.start).total_seconds()


# ── Dataset loading ───────────────────────────────────────────────────────────
def load_dalton(data_root: str) -> pd.DataFrame:
    csv_files = glob.glob(os.path.join(data_root, "**", "*.csv"), recursive=True)
    print(f"Found {len(csv_files)} CSV files — loading …")

    frames = []
    for fpath in csv_files:
        try:
            df_tmp = pd.read_csv(fpath, low_memory=False)
            rename = {k: v for k, v in COL_MAP.items() if k in df_tmp.columns}
            df_tmp = df_tmp.rename(columns=rename)
            keep   = [v for v in COL_MAP.values() if v in df_tmp.columns]
            df_tmp["site"] = os.path.basename(os.path.dirname(fpath))
            frames.append(df_tmp[keep + ["site"]])
        except Exception as exc:
            print(f"  Skipped {fpath}: {exc}")

    df = pd.concat(frames, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["pm25"]      = pd.to_numeric(df["pm25"],      errors="coerce")
    df = (
        df.dropna(subset=["timestamp", "pm25"])
          .sort_values("timestamp")
          .reset_index(drop=True)
    )
    print(f"Loaded {len(df):,} rows  |  "
          f"{df['timestamp'].min().date()} → {df['timestamp'].max().date()}\n")
    return df


# ── Spike detection ───────────────────────────────────────────────────────────
def detect_spikes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Mark rows where PM2.5 rose by > SPIKE_DELTA over the previous SPIKE_WINDOW
    rows.  A spike is the single peak row in each contiguous spike cluster.
    """
    df = df.copy()
    df["pm25_ma"] = df["pm25"].rolling(MA_WINDOW, min_periods=1, center=True).mean()

    # Rolling max-rise: max value in window minus value at window start
    rolling_min = df["pm25"].rolling(SPIKE_WINDOW, min_periods=1).min()
    df["roc"]   = df["pm25"] - rolling_min          # rise over previous window

    df["is_spike"] = df["roc"] >= SPIKE_DELTA

    # Keep only the peak within each contiguous True cluster
    spike_group = (df["is_spike"] != df["is_spike"].shift()).cumsum()
    df["spike_group"] = np.where(df["is_spike"], spike_group, -1)

    peak_idx = (
        df[df["is_spike"]]
        .groupby("spike_group")["pm25"]
        .idxmax()
    )
    df["is_spike_peak"] = df.index.isin(peak_idx)

    return df


# ── Degradation event detection ───────────────────────────────────────────────
def detect_events(df: pd.DataFrame) -> List[DegradationEvent]:
    """
    Find sustained periods where PM2.5 > PM25_THRESHOLD, respecting
    MIN_EVENT_DURATION and merging events separated by < MERGE_GAP seconds.
    """
    above  = df["pm25"] > PM25_THRESHOLD
    change = above.astype(int).diff().fillna(0)

    starts = df.index[change == 1].tolist()
    ends   = df.index[change == -1].tolist()

    # Handle edge cases: series starts/ends above threshold
    if above.iloc[0]:
        starts = [df.index[0]] + starts
    if above.iloc[-1]:
        ends = ends + [df.index[-1]]

    if not starts or not ends:
        return []

    # Pair starts with ends
    raw_events = []
    for s, e in zip(starts, ends):
        if e < s:
            continue
        t_start  = df.loc[s, "timestamp"]
        t_end    = df.loc[e, "timestamp"]
        peak_val = df.loc[s:e, "pm25"].max()
        site     = df.loc[s, "site"]
        raw_events.append(DegradationEvent(t_start, t_end, peak_val, site))

    if not raw_events:
        return []

    # Filter minimum duration
    raw_events = [ev for ev in raw_events
                  if ev.duration_s >= MIN_EVENT_DURATION]

    # Merge events with gap < MERGE_GAP
    merged: List[DegradationEvent] = [raw_events[0]]
    for ev in raw_events[1:]:
        gap = (ev.start - merged[-1].end).total_seconds()
        if gap <= MERGE_GAP:
            # Extend last event
            merged[-1] = DegradationEvent(
                start=merged[-1].start,
                end=ev.end,
                peak=max(merged[-1].peak, ev.peak),
                site=merged[-1].site,
            )
        else:
            merged.append(ev)

    return merged


# ── Per-site summary ──────────────────────────────────────────────────────────
def print_summary(df: pd.DataFrame, events: List[DegradationEvent],
                  spikes: pd.DataFrame) -> None:
    spike_count = spikes["is_spike_peak"].sum()

    print("=" * 65)
    print("  PM2.5 Spike & Degradation Event Summary")
    print("=" * 65)
    print(f"  PM2.5 threshold          : {PM25_THRESHOLD} µg/m³")
    print(f"  Spike delta              : {SPIKE_DELTA} µg/m³ over {SPIKE_WINDOW} samples")
    print(f"  Min event duration       : {MIN_EVENT_DURATION} s")
    print(f"  Merge gap                : {MERGE_GAP} s")
    print("-" * 65)
    print(f"  Total spike detections   : {spike_count:,}")
    print(f"  Total degradation events : {len(events):,}")
    if events:
        durations  = [e.duration_s for e in events]
        peaks      = [e.peak       for e in events]
        print(f"  Avg event duration       : {np.mean(durations)/60:.1f} min")
        print(f"  Longest event            : {max(durations)/60:.1f} min")
        print(f"  Peak PM2.5 across events : {max(peaks):.1f} µg/m³")
    print("=" * 65)

    # Per-site breakdown
    if events:
        from collections import Counter
        site_counts = Counter(e.site for e in events)
        print("\n  Degradation events per site:")
        print(f"  {'Site':<12}  {'Events':>6}  {'Total duration (min)':>22}  {'Max peak':>10}")
        print("  " + "-" * 57)
        for site, cnt in sorted(site_counts.items(), key=lambda x: -x[1]):
            site_events = [e for e in events if e.site == site]
            total_dur   = sum(e.duration_s for e in site_events) / 60
            max_peak    = max(e.peak for e in site_events)
            print(f"  {site:<12}  {cnt:>6}  {total_dur:>22.1f}  {max_peak:>10.1f}")
        print()


# ── Plotting helpers ──────────────────────────────────────────────────────────
_STYLE = dict(facecolor="#F4F4F4")
_GRID  = dict(linestyle="--", linewidth=0.5, alpha=0.55, color="white")


def _format_xaxis(ax):
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=10))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=25, ha="right", fontsize=9)


# ── Plot 1: full timeseries with spikes and events ────────────────────────────
def plot_overview(df: pd.DataFrame, events: List[DegradationEvent],
                  output_dir: str) -> None:
    ds = df.iloc[::10]   # downsample for performance

    fig, ax = plt.subplots(figsize=(18, 5))
    fig.patch.set_facecolor("#F9F9F9")
    ax.set(**_STYLE)

    # Degradation event shading
    for ev in events:
        ax.axvspan(ev.start, ev.end, color="salmon", alpha=0.18, zorder=0)

    # Raw PM2.5
    ax.plot(ds["timestamp"], ds["pm25"],
            color="#E05C5C", linewidth=0.4, alpha=0.35, label="Raw PM2.5", zorder=1)

    # Moving average
    ax.plot(df["timestamp"], df["pm25_ma"],
            color="#C0392B", linewidth=1.6, label=f"{MA_WINDOW}s MA", zorder=2)

    # Threshold line
    ax.axhline(PM25_THRESHOLD, color="darkred", linestyle="--",
               linewidth=1.4, alpha=0.8, label=f"Threshold {PM25_THRESHOLD} µg/m³", zorder=3)

    # Spike peaks
    spk = df[df["is_spike_peak"]]
    ax.scatter(spk["timestamp"], spk["pm25"],
               c="gold", edgecolors="darkorange", s=40, zorder=5,
               label=f"Spike peak (Δ≥{SPIKE_DELTA} µg/m³)")

    ax.set_title("PM2.5 Over Time — Spikes & Degradation Events",
                 fontsize=14, fontweight="bold", pad=10)
    ax.set_xlabel("Time", fontsize=11)
    ax.set_ylabel("PM2.5 (µg/m³)", fontsize=11)
    ax.yaxis.grid(True, **_GRID)
    ax.set_axisbelow(True)

    # Custom legend entry for event shading
    shade_patch = mpatches.Patch(color="salmon", alpha=0.4,
                                 label=f"Degradation event (>{PM25_THRESHOLD} µg/m³)")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles=handles + [shade_patch], fontsize=9,
              loc="upper right", framealpha=0.85)

    _format_xaxis(ax)
    plt.tight_layout()
    out = os.path.join(output_dir, "pm25_spikes_overview.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out}")


# ── Plot 2: rate-of-change (spike signal) ────────────────────────────────────
def plot_roc(df: pd.DataFrame, output_dir: str) -> None:
    ds = df.iloc[::10]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(18, 7), sharex=True,
                                    gridspec_kw={"height_ratios": [2, 1]})
    fig.patch.set_facecolor("#F9F9F9")
    for ax in (ax1, ax2):
        ax.set(**_STYLE)

    # Top: PM2.5 with spike markers
    ax1.plot(ds["timestamp"], ds["pm25"],
             color="#E05C5C", linewidth=0.4, alpha=0.35, label="Raw PM2.5")
    ax1.plot(df["timestamp"], df["pm25_ma"],
             color="#C0392B", linewidth=1.5, label=f"{MA_WINDOW}s MA")
    ax1.axhline(PM25_THRESHOLD, color="darkred", linestyle="--",
                linewidth=1.3, alpha=0.7, label=f"{PM25_THRESHOLD} µg/m³ threshold")
    spk = df[df["is_spike_peak"]]
    ax1.scatter(spk["timestamp"], spk["pm25"],
                c="gold", edgecolors="darkorange", s=45, zorder=5,
                label="Spike peak")
    ax1.set_ylabel("PM2.5 (µg/m³)", fontsize=10)
    ax1.legend(fontsize=8, loc="upper right", framealpha=0.85)
    ax1.yaxis.grid(True, **_GRID)
    ax1.set_axisbelow(True)
    ax1.set_title("PM2.5 & Rate-of-Change (Spike Detection Signal)",
                  fontsize=13, fontweight="bold", pad=8)

    # Bottom: rate-of-change
    roc_ds = df.iloc[::10]
    ax2.fill_between(roc_ds["timestamp"], roc_ds["roc"],
                     where=roc_ds["roc"] >= SPIKE_DELTA,
                     color="gold", alpha=0.8, label=f"Rise ≥ {SPIKE_DELTA} µg/m³")
    ax2.fill_between(roc_ds["timestamp"], roc_ds["roc"],
                     where=roc_ds["roc"] < SPIKE_DELTA,
                     color="#5B9BD5", alpha=0.4, label="Normal rise")
    ax2.axhline(SPIKE_DELTA, color="darkorange", linestyle="--",
                linewidth=1.2, label=f"Spike threshold Δ={SPIKE_DELTA}")
    ax2.set_ylabel(f"Rise over\n{SPIKE_WINDOW} samples (µg/m³)", fontsize=9)
    ax2.set_xlabel("Time", fontsize=10)
    ax2.legend(fontsize=8, loc="upper right", framealpha=0.85)
    ax2.yaxis.grid(True, **_GRID)
    ax2.set_axisbelow(True)

    _format_xaxis(ax2)
    plt.tight_layout()
    out = os.path.join(output_dir, "pm25_roc_signal.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out}")


# ── Plot 3: event duration & peak distribution ────────────────────────────────
def plot_event_stats(events: List[DegradationEvent], output_dir: str) -> None:
    if not events:
        print("  No degradation events to plot statistics for.")
        return

    durations_min = [e.duration_s / 60 for e in events]
    peaks         = [e.peak           for e in events]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
    fig.patch.set_facecolor("#F9F9F9")
    fig.suptitle("Degradation Event Statistics", fontsize=13,
                 fontweight="bold", y=1.02)

    # Duration histogram
    ax1.set(**_STYLE)
    ax1.hist(durations_min, bins=30, color="#5B9BD5", edgecolor="white", linewidth=0.5)
    ax1.axvline(np.mean(durations_min), color="darkblue", linestyle="--",
                linewidth=1.5, label=f"Mean {np.mean(durations_min):.1f} min")
    ax1.set_title("Event Duration Distribution")
    ax1.set_xlabel("Duration (minutes)")
    ax1.set_ylabel("Count")
    ax1.legend(fontsize=9)
    ax1.yaxis.grid(True, **_GRID)
    ax1.set_axisbelow(True)

    # Peak PM2.5 histogram
    ax2.set(**_STYLE)
    ax2.hist(peaks, bins=30, color="#E05C5C", edgecolor="white", linewidth=0.5)
    ax2.axvline(PM25_THRESHOLD, color="darkred", linestyle="--",
                linewidth=1.5, label=f"Threshold {PM25_THRESHOLD} µg/m³")
    ax2.axvline(np.mean(peaks), color="maroon", linestyle="-.",
                linewidth=1.5, label=f"Mean peak {np.mean(peaks):.1f} µg/m³")
    ax2.set_title("Peak PM2.5 per Event")
    ax2.set_xlabel("Peak PM2.5 (µg/m³)")
    ax2.set_ylabel("Count")
    ax2.legend(fontsize=9)
    ax2.yaxis.grid(True, **_GRID)
    ax2.set_axisbelow(True)

    plt.tight_layout()
    out = os.path.join(output_dir, "event_statistics.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out}")


# ── Plot 4: per-site event count bar chart ────────────────────────────────────
def plot_site_breakdown(events: List[DegradationEvent], output_dir: str) -> None:
    if not events:
        return

    from collections import Counter
    site_counts = Counter(e.site for e in events)
    sites  = sorted(site_counts, key=lambda s: -site_counts[s])
    counts = [site_counts[s] for s in sites]

    fig, ax = plt.subplots(figsize=(max(8, len(sites) * 0.55), 5))
    fig.patch.set_facecolor("#F9F9F9")
    ax.set(**_STYLE)

    bars = ax.bar(sites, counts, color="#E05C5C", edgecolor="white", linewidth=0.5)
    ax.bar_label(bars, padding=3, fontsize=8)

    ax.set_title("Degradation Events per Site", fontsize=13,
                 fontweight="bold", pad=8)
    ax.set_xlabel("Site", fontsize=11)
    ax.set_ylabel("Number of Events", fontsize=11)
    plt.xticks(rotation=40, ha="right", fontsize=9)
    ax.yaxis.grid(True, **_GRID)
    ax.set_axisbelow(True)

    plt.tight_layout()
    out = os.path.join(output_dir, "events_per_site.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out}")


# ── Entry point ───────────────────────────────────────────────────────────────
def main():
    print("=" * 65)
    print("  analyze_pm_spikes.py — PM2.5 Spike & Event Detection")
    print("=" * 65 + "\n")

    # 1. Load
    df = load_dalton(DATA_ROOT)

    # 2. Spike detection (adds is_spike_peak, roc, pm25_ma columns)
    print("Detecting spikes …")
    df = detect_spikes(df)
    spike_count = int(df["is_spike_peak"].sum())
    print(f"  → {spike_count:,} spike peaks detected\n")

    # 3. Degradation event detection
    print("Detecting degradation events …")
    events = detect_events(df)
    print(f"  → {len(events):,} degradation events detected\n")

    # 4. Summary table
    print_summary(df, events, df)

    # 5. Plots
    print("Generating plots …")
    plot_overview(df, events, OUTPUT_DIR)
    plot_roc(df, OUTPUT_DIR)
    plot_event_stats(events, OUTPUT_DIR)
    plot_site_breakdown(events, OUTPUT_DIR)

    print(f"\nAll figures saved to: {OUTPUT_DIR}")
    print("=" * 65)


if __name__ == "__main__":
    main()
