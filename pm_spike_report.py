"""
pm_spike_report.py
------------------
Loads the Dalton dataset, runs spike & degradation-event detection, and
prints a structured text report to stdout.  The same report is saved to
  reports/pm_spike_report.txt

Detection rules (mirrors analyze_pm_spikes.py):
  Spike            – PM2.5 rose >= SPIKE_DELTA µg/m³ over the previous
                     SPIKE_WINDOW samples (rate-of-change trigger).
  Degradation event– Sustained period where PM2.5 > PM25_THRESHOLD for
                     >= MIN_EVENT_DURATION seconds; consecutive events
                     separated by < MERGE_GAP seconds are merged.

Severity tiers for individual spikes:
  LOW      15 – 29  µg/m³ rise
  MEDIUM   30 – 49  µg/m³ rise
  HIGH     50 – 74  µg/m³ rise
  CRITICAL >= 75    µg/m³ rise
"""

import os
import sys
import glob
import warnings
import textwrap
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from io import StringIO
from typing import List

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

# ── Configuration ─────────────────────────────────────────────────────────────
DATA_ROOT          = r"d:\Projects\AQI\dalton-dataset-files\Data"
REPORT_DIR         = r"d:\Projects\AQI\reports"
PM25_THRESHOLD     = 60     # µg/m³
SPIKE_DELTA        = 15     # µg/m³ minimum rise
SPIKE_WINDOW       = 10     # rows
MIN_EVENT_DURATION = 60     # seconds
MERGE_GAP          = 120    # seconds
MA_WINDOW          = 60     # rows (moving average for context)
TOP_N_SPIKES       = 10     # number of top spikes to list in report

SEVERITY_TIERS = [
    (75,  float("inf"), "CRITICAL"),
    (50,  75,           "HIGH    "),
    (30,  50,           "MEDIUM  "),
    (15,  30,           "LOW     "),
]

COL_MAP = {
    "ts"     : "timestamp",
    "T"      : "temperature",
    "H"      : "humidity",
    "PMS2_5" : "pm25",
}

os.makedirs(REPORT_DIR, exist_ok=True)


# ── Data structures ───────────────────────────────────────────────────────────
@dataclass
class DegradationEvent:
    start:      pd.Timestamp
    end:        pd.Timestamp
    peak:       float
    site:       str
    duration_s: float = field(init=False)

    def __post_init__(self):
        self.duration_s = (self.end - self.start).total_seconds()


# ── Loading ───────────────────────────────────────────────────────────────────
def load_dalton(data_root: str) -> pd.DataFrame:
    csv_files = glob.glob(os.path.join(data_root, "**", "*.csv"), recursive=True)
    if not csv_files:
        sys.exit(f"[ERROR] No CSV files found under: {data_root}")

    _print(f"Found {len(csv_files)} CSV files — loading …")
    frames = []
    for fpath in csv_files:
        try:
            df_tmp = pd.read_csv(fpath, low_memory=False)
            rename = {k: v for k, v in COL_MAP.items() if k in df_tmp.columns}
            df_tmp = df_tmp.rename(columns=rename)
            keep   = [v for v in COL_MAP.values() if v in df_tmp.columns]
            if "timestamp" not in df_tmp.columns or "pm25" not in df_tmp.columns:
                continue
            # Parse per-file — much faster than parsing one giant concat
            df_tmp["timestamp"] = pd.to_datetime(df_tmp["timestamp"], errors="coerce")
            df_tmp["pm25"]      = pd.to_numeric(df_tmp["pm25"], errors="coerce")
            df_tmp = df_tmp.dropna(subset=["timestamp", "pm25"])
            if df_tmp.empty:
                continue
            df_tmp["site"] = os.path.basename(os.path.dirname(fpath))
            df_tmp["file"] = os.path.basename(fpath)
            frames.append(df_tmp[keep + ["site", "file"]])
        except Exception as exc:
            _print(f"  Skipped {fpath}: {exc}")

    df = pd.concat(frames, ignore_index=True, copy=False)
    df.sort_values("timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)
    _print(f"  → {len(df):,} valid rows across {df['site'].nunique()} sites\n")
    return df


# ── Spike detection ───────────────────────────────────────────────────────────
def detect_spikes(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    rolling_min   = df["pm25"].rolling(SPIKE_WINDOW, min_periods=1).min()
    df["roc"]     = df["pm25"] - rolling_min
    df["is_spike"] = df["roc"] >= SPIKE_DELTA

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
    above  = df["pm25"] > PM25_THRESHOLD
    change = above.astype(int).diff().fillna(0)

    starts = df.index[change == 1].tolist()
    ends   = df.index[change == -1].tolist()
    if above.iloc[0]:  starts = [df.index[0]] + starts
    if above.iloc[-1]: ends   = ends + [df.index[-1]]
    if not starts or not ends:
        return []

    raw_events = []
    for s, e in zip(starts, ends):
        if e < s:
            continue
        raw_events.append(DegradationEvent(
            start=df.loc[s, "timestamp"],
            end  =df.loc[e, "timestamp"],
            peak =df.loc[s:e, "pm25"].max(),
            site =df.loc[s, "site"],
        ))

    raw_events = [ev for ev in raw_events if ev.duration_s >= MIN_EVENT_DURATION]
    if not raw_events:
        return []

    merged: List[DegradationEvent] = [raw_events[0]]
    for ev in raw_events[1:]:
        gap = (ev.start - merged[-1].end).total_seconds()
        if gap <= MERGE_GAP:
            merged[-1] = DegradationEvent(
                start=merged[-1].start,
                end  =ev.end,
                peak =max(merged[-1].peak, ev.peak),
                site =merged[-1].site,
            )
        else:
            merged.append(ev)
    return merged


# ── Severity helper ───────────────────────────────────────────────────────────
def classify_spike(roc: float) -> str:
    for lo, hi, label in SEVERITY_TIERS:
        if lo <= roc < hi:
            return label
    return "LOW     "


# ── Report output buffer ──────────────────────────────────────────────────────
_buf = StringIO()

def _print(*args, **kwargs):
    """Print to both stdout and the internal buffer."""
    print(*args, **kwargs)
    print(*args, **kwargs, file=_buf)

def _line(char="─", width=72):
    _print(char * width)

def _header(title: str):
    _line("═")
    _print(f"  {title}")
    _line("═")

def _section(title: str):
    _print()
    _line()
    _print(f"  {title}")
    _line()


# ── Report sections ───────────────────────────────────────────────────────────
def report_dataset(df: pd.DataFrame):
    _header("PM2.5 SPIKE ANALYSIS REPORT")
    _print(f"  Generated : {datetime.now().strftime('%Y-%m-%d  %H:%M:%S')}")
    _print(f"  Data root : {DATA_ROOT}")
    _print()
    _print(f"  Date range   : {df['timestamp'].min().date()}  →  {df['timestamp'].max().date()}")
    _print(f"  Total rows   : {len(df):,}")
    _print(f"  Sites        : {df['site'].nunique()}  "
           f"({', '.join(sorted(df['site'].unique()))})")
    _print(f"  Sensor files : {df['file'].nunique()}")
    _print()
    _print(f"  Detection configuration")
    _print(f"    PM2.5 threshold      : {PM25_THRESHOLD} µg/m³")
    _print(f"    Spike delta          : >= {SPIKE_DELTA} µg/m³ over {SPIKE_WINDOW} samples")
    _print(f"    Min event duration   : {MIN_EVENT_DURATION} s")
    _print(f"    Event merge gap      : {MERGE_GAP} s")


def report_global_pm25(df: pd.DataFrame):
    _section("1. GLOBAL PM2.5 STATISTICS")
    pm = df["pm25"]
    pct_above = (pm > PM25_THRESHOLD).mean() * 100

    _print(f"  {'Metric':<30}  {'Value':>12}")
    _line("·")
    _print(f"  {'Min (µg/m³)':<30}  {pm.min():>12.2f}")
    _print(f"  {'Max (µg/m³)':<30}  {pm.max():>12.2f}")
    _print(f"  {'Mean (µg/m³)':<30}  {pm.mean():>12.2f}")
    _print(f"  {'Median (µg/m³)':<30}  {pm.median():>12.2f}")
    _print(f"  {'Std dev (µg/m³)':<30}  {pm.std():>12.2f}")
    _print(f"  {'95th percentile (µg/m³)':<30}  {pm.quantile(0.95):>12.2f}")
    _print(f"  {'99th percentile (µg/m³)':<30}  {pm.quantile(0.99):>12.2f}")
    _print(f"  {'Rows above threshold (%)':<30}  {pct_above:>11.2f}%")


def report_spike_summary(spikes: pd.DataFrame):
    peaks = spikes[spikes["is_spike_peak"]].copy()
    total = len(peaks)

    _section("2. SPIKE DETECTION SUMMARY")
    _print(f"  Total spike peaks detected : {total:,}")

    if total == 0:
        _print("  No spikes detected.")
        return

    severity_counts = Counter(classify_spike(r) for r in peaks["roc"])
    _print()
    _print(f"  {'Severity':<12}  {'Count':>7}  {'% of spikes':>12}  {'Rise range (µg/m³)'}")
    _line("·")
    for lo, hi, label in SEVERITY_TIERS:
        cnt = severity_counts.get(label, 0)
        pct = cnt / total * 100 if total else 0
        hi_str = f"{hi:.0f}" if hi != float("inf") else "∞"
        _print(f"  {label:<12}  {cnt:>7,}  {pct:>11.1f}%  {lo}–{hi_str}")

    roc = peaks["roc"]
    _print()
    _print(f"  Mean spike rise   : {roc.mean():.2f} µg/m³")
    _print(f"  Max spike rise    : {roc.max():.2f} µg/m³")
    _print(f"  Median spike rise : {roc.median():.2f} µg/m³")


def report_top_spikes(spikes: pd.DataFrame, n: int = TOP_N_SPIKES):
    peaks = (
        spikes[spikes["is_spike_peak"]]
        .nlargest(n, "roc")
        .reset_index(drop=True)
    )
    if peaks.empty:
        return

    _section(f"3. TOP {n} LARGEST SPIKES  (by PM2.5 rise)")
    _print(f"  {'#':<4}  {'Timestamp':<22}  {'Site':<8}  "
           f"{'PM2.5 (µg/m³)':>14}  {'Rise (µg/m³)':>13}  {'Severity'}")
    _line("·")
    for i, row in peaks.iterrows():
        sev = classify_spike(row["roc"]).strip()
        _print(f"  {i+1:<4}  {str(row['timestamp']):<22}  {row['site']:<8}  "
               f"  {row['pm25']:>12.2f}  {row['roc']:>13.2f}  {sev}")


def report_degradation_events(events: List[DegradationEvent]):
    total = len(events)
    _section("4. DEGRADATION EVENT SUMMARY")
    _print(f"  Total events : {total:,}")

    if total == 0:
        _print("  No degradation events detected.")
        return

    durations = [e.duration_s for e in events]
    peaks     = [e.peak       for e in events]

    _print(f"  {'Metric':<35}  {'Value':>10}")
    _line("·")
    _print(f"  {'Total event time (min)':<35}  {sum(durations)/60:>10.1f}")
    _print(f"  {'Mean event duration (min)':<35}  {np.mean(durations)/60:>10.1f}")
    _print(f"  {'Median event duration (min)':<35}  {np.median(durations)/60:>10.1f}")
    _print(f"  {'Shortest event (min)':<35}  {min(durations)/60:>10.1f}")
    _print(f"  {'Longest event (min)':<35}  {max(durations)/60:>10.1f}")
    _print(f"  {'Mean peak PM2.5 (µg/m³)':<35}  {np.mean(peaks):>10.2f}")
    _print(f"  {'Max peak PM2.5 (µg/m³)':<35}  {max(peaks):>10.2f}")


def report_per_site(df: pd.DataFrame, spikes: pd.DataFrame, events: List[DegradationEvent]):
    _section("5. PER-SITE BREAKDOWN")

    sites      = sorted(df["site"].unique())
    site_evt   = defaultdict(list)
    for ev in events:
        site_evt[ev.site].append(ev)

    spike_by_site = spikes[spikes["is_spike_peak"]].groupby("site").size().to_dict()

    _print(f"  {'Site':<8}  {'Rows':>9}  {'Mean PM2.5':>10}  "
           f"{'Max PM2.5':>10}  {'Spikes':>7}  {'Events':>7}  {'Longest evt (min)':>18}")
    _line("·")

    for site in sites:
        s_df       = df[df["site"] == site]["pm25"]
        n_spikes   = spike_by_site.get(site, 0)
        n_events   = len(site_evt[site])
        longest    = (
            max(e.duration_s for e in site_evt[site]) / 60
            if site_evt[site] else 0.0
        )
        _print(f"  {site:<8}  {len(s_df):>9,}  {s_df.mean():>10.2f}  "
               f"{s_df.max():>10.2f}  {n_spikes:>7,}  {n_events:>7,}  {longest:>18.1f}")


def report_temporal_patterns(spikes: pd.DataFrame, events: List[DegradationEvent]):
    _section("6. TEMPORAL PATTERNS")

    # Spike distribution by hour of day
    peaks = spikes[spikes["is_spike_peak"]].copy()
    if not peaks.empty:
        peaks["hour"] = peaks["timestamp"].dt.hour
        hourly = peaks.groupby("hour").size()
        peak_hour = int(hourly.idxmax())
        _print(f"  Spikes by hour of day (UTC):")
        _print(f"  {'Hour':<6}  {'Count':>6}  Bar")
        _line("·")
        max_count = int(hourly.max())
        for hour in range(24):
            cnt  = int(hourly.get(hour, 0))
            bar_len = int(cnt / max_count * 30) if max_count else 0
            marker = " ◄ peak" if hour == peak_hour else ""
            _print(f"  {hour:02d}:00  {cnt:>6}  {'█' * bar_len}{marker}")

    # Degradation events by day of week
    if events:
        _print()
        _print(f"  Degradation events by day of week:")
        day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        day_counts = Counter(ev.start.dayofweek for ev in events)
        _print(f"  {'Day':<6}  {'Events':>7}")
        _line("·")
        for i, name in enumerate(day_names):
            _print(f"  {name:<6}  {day_counts.get(i, 0):>7}")


def report_risk_assessment(df: pd.DataFrame, spikes: pd.DataFrame, events: List[DegradationEvent]):
    _section("7. RISK ASSESSMENT")

    pm            = df["pm25"]
    n_spikes      = int(spikes["is_spike_peak"].sum())
    n_events      = len(events)
    pct_above     = (pm > PM25_THRESHOLD).mean() * 100
    critical_spikes = int(
        (spikes[spikes["is_spike_peak"]]["roc"] >= 75).sum()
    )

    # Simple score: 0–100
    score = min(100, int(
        pct_above * 0.5 +
        (n_spikes / max(len(df) / 3600, 1)) * 10 +
        critical_spikes * 2 +
        (n_events / max(len(df) / 86400, 1)) * 5
    ))

    if score >= 70:   risk_level, color_hint = "HIGH RISK",    "⚠️"
    elif score >= 35: risk_level, color_hint = "MODERATE RISK","⚡"
    else:             risk_level, color_hint = "LOW RISK",     "✔"

    _print(f"  {color_hint}  Overall Risk Level : {risk_level}  (score {score}/100)")
    _print()
    _print(f"  Key drivers:")
    _print(f"    • {pct_above:.1f}% of readings exceed {PM25_THRESHOLD} µg/m³")
    _print(f"    • {n_spikes:,} spike events detected  ({critical_spikes:,} CRITICAL)")
    _print(f"    • {n_events:,} sustained degradation events")
    if n_events:
        worst = max(events, key=lambda e: e.peak)
        _print(f"    • Worst event: {worst.duration_s/60:.1f} min at site '{worst.site}' "
               f"(peak {worst.peak:.1f} µg/m³)")
    _print()
    _print(f"  Recommendations:")
    if pct_above > 10:
        _print(f"    → Ventilation improvements recommended — sustained high-PM2.5 exposure.")
    if critical_spikes > 0:
        _print(f"    → Investigate emission sources triggering CRITICAL spikes (rise > 75 µg/m³).")
    if n_events > 50:
        _print(f"    → High event frequency — consider real-time alerting on edge device.")
    if score < 35:
        _print(f"    → Air quality generally acceptable. Continue routine monitoring.")


# ── Per-site processing (keeps memory + runtime manageable) ──────────────────
MAX_ROWS_PER_SITE = 500_000   # cap per site to stay fast even on large datasets

def process_all_sites(df: pd.DataFrame):
    """
    Run spike + event detection per site, then return:
      - df_all   : full dataframe with is_spike_peak / roc columns
      - all_events: list of DegradationEvent across all sites
    """
    rng      = np.random.default_rng(42)
    site_dfs = []
    all_events: List[DegradationEvent] = []
    sites    = sorted(df["site"].unique())

    for site in sites:
        s_df = df[df["site"] == site].copy().reset_index(drop=True)

        # Cap per site
        if len(s_df) > MAX_ROWS_PER_SITE:
            idx   = rng.choice(len(s_df), MAX_ROWS_PER_SITE, replace=False)
            s_df  = s_df.iloc[np.sort(idx)].reset_index(drop=True)

        s_df   = detect_spikes(s_df)
        events = detect_events(s_df)
        all_events.extend(events)
        site_dfs.append(s_df)
        _print(f"    {site:<8}: {int(s_df['is_spike_peak'].sum()):>6,} spikes  "
               f"| {len(events):>4,} events  ({len(s_df):,} rows)")

    df_all = pd.concat(site_dfs, ignore_index=True)
    return df_all, all_events


# ── Entry point ───────────────────────────────────────────────────────────────
def main():
    # Load
    df_raw = load_dalton(DATA_ROOT)

    # Per-site spike + event detection
    _print(f"Running per-site detection across {df_raw['site'].nunique()} sites …")
    df, events = process_all_sites(df_raw)

    total_spikes = int(df["is_spike_peak"].sum())
    _print(f"\n  → {total_spikes:,} total spike peaks | {len(events):,} total degradation events\n")

    # Report sections
    report_dataset(df_raw)
    report_global_pm25(df)
    report_spike_summary(df)
    report_top_spikes(df)
    report_degradation_events(events)
    report_per_site(df, df, events)
    report_temporal_patterns(df, events)
    report_risk_assessment(df, df, events)

    # Footer
    _print()
    _line("═")
    _print("  END OF REPORT")
    _line("═")

    # Save to file
    report_path = os.path.join(REPORT_DIR, "pm_spike_report.txt")
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write(_buf.getvalue())
    print(f"\n  Report saved → {report_path}")


if __name__ == "__main__":
    main()
