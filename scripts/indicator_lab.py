#!/usr/bin/env python3
import argparse
import os
from glob import glob
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


DEFAULT_DATA_DIR = "/Users/henry/Desktop/AI_Stock_Data/Stock_market"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate indicators from Stock_market snapshots and compare usefulness via IC and quantile returns."
    )
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="Stock_market directory")
    parser.add_argument("--dates", required=True, help="Comma-separated dates, e.g. 2026-02-03,2026-02-02")
    parser.add_argument("--max-files", type=int, default=0, help="Max snapshot files per date (0 = all)")
    parser.add_argument("--sample", type=int, default=0, help="Sample N symbols (0 = all)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling")
    parser.add_argument("--horizons", default="3,6,12", help="Forward return horizons in intervals, e.g. 3,6,12")
    parser.add_argument("--out-dir", default="/Users/henry/Desktop/stock_AImobile/outputs/indicator_lab")
    parser.add_argument("--plot-horizon", type=int, default=6, help="Horizon to use for bar/quantile plots")
    return parser.parse_args()


def list_snapshot_files(data_dir: str, date_str: str, max_files: int) -> List[str]:
    pattern = os.path.join(data_dir, date_str, "*.csv")
    files = sorted(glob(pattern))
    if max_files and max_files > 0:
        files = files[:max_files]
    return files


def load_snapshots(files: List[str]) -> pd.DataFrame:
    usecols = [
        "datetime",
        "code",
        "latest_price",
        "volume",
        "turnover",
        "main_net_inflow_amount",
    ]
    frames = []
    for f in files:
        df = pd.read_csv(f, usecols=usecols)
        frames.append(df)
    data = pd.concat(frames, ignore_index=True)
    data["datetime"] = pd.to_datetime(data["datetime"])
    return data


def sample_codes(df: pd.DataFrame, sample_n: int, seed: int) -> pd.DataFrame:
    if sample_n <= 0:
        return df
    codes = df["code"].dropna().unique()
    if sample_n >= len(codes):
        return df
    rng = np.random.default_rng(seed)
    picked = rng.choice(codes, size=sample_n, replace=False)
    return df[df["code"].isin(picked)].copy()


def add_indicators(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    df = df.sort_values(["code", "datetime"]).copy()
    df["price"] = df["latest_price"].astype(float)

    g = df.groupby("code", group_keys=False)

    # Interval deltas from cumulative fields
    df["vol_delta"] = g["volume"].diff()
    df["turnover_delta"] = g["turnover"].diff()
    df["flow_delta"] = g["main_net_inflow_amount"].diff()

    # Clip negative deltas (resets or data issues)
    for col in ["vol_delta", "turnover_delta", "flow_delta"]:
        df[col] = df[col].where(df[col] >= 0)

    features = []

    # Simple returns
    df["ret_1"] = g["price"].pct_change()
    features.append("ret_1")

    # Moving averages and momentum
    windows = [3, 6, 12, 24]
    for w in windows:
        sma = g["price"].transform(lambda s: s.rolling(w).mean())
        ema = g["price"].transform(lambda s: s.ewm(span=w, adjust=False).mean())
        df[f"sma_ratio_{w}"] = df["price"] / sma - 1.0
        df[f"ema_ratio_{w}"] = df["price"] / ema - 1.0
        df[f"mom_{w}"] = g["price"].transform(lambda s: s.pct_change(w))
        features.extend([f"sma_ratio_{w}", f"ema_ratio_{w}", f"mom_{w}"])

    # RSI (14 intervals)
    rsi_window = 14
    def rsi(series: pd.Series) -> pd.Series:
        delta = series.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.ewm(alpha=1 / rsi_window, min_periods=rsi_window, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / rsi_window, min_periods=rsi_window, adjust=False).mean()
        rs = avg_gain / avg_loss
        return 100 - (100 / (1 + rs))

    df["rsi_14"] = g["price"].transform(rsi)
    features.append("rsi_14")

    # MACD (12, 26, 9)
    ema_fast = g["price"].transform(lambda s: s.ewm(span=12, adjust=False).mean())
    ema_slow = g["price"].transform(lambda s: s.ewm(span=26, adjust=False).mean())
    df["macd"] = ema_fast - ema_slow
    df["macd_signal"] = g["macd"].transform(lambda s: s.ewm(span=9, adjust=False).mean())
    df["macd_hist"] = df["macd"] - df["macd_signal"]
    features.extend(["macd", "macd_signal", "macd_hist"])

    # Bollinger z-score (20)
    boll_w = 20
    ma = g["price"].transform(lambda s: s.rolling(boll_w).mean())
    std = g["price"].transform(lambda s: s.rolling(boll_w).std())
    df["boll_z"] = (df["price"] - ma) / std
    features.append("boll_z")

    # Volume/turnover/flow deltas
    features.extend(["vol_delta", "turnover_delta", "flow_delta"])

    return df, features


def add_targets(df: pd.DataFrame, horizons: List[int]) -> List[str]:
    g = df.groupby("code", group_keys=False)
    targets = []
    for h in horizons:
        col = f"fwd_ret_{h}"
        df[col] = g["price"].shift(-h) / df["price"] - 1.0
        targets.append(col)
    return targets


def mean_ic_by_time(df: pd.DataFrame, feature: str, target: str) -> Tuple[float, float, int]:
    sub = df[["datetime", feature, target]].dropna()
    if sub.empty:
        return np.nan, np.nan, 0

    def corr_at_time(g: pd.DataFrame, method: str) -> float:
        return g[feature].corr(g[target], method=method)

    ic = sub.groupby("datetime").apply(lambda g: corr_at_time(g, "pearson"))
    ric = sub.groupby("datetime").apply(lambda g: corr_at_time(g, "spearman"))
    return ic.mean(), ric.mean(), int(ic.count())


def quantile_return_curve(df: pd.DataFrame, feature: str, target: str, q: int = 5) -> pd.Series:
    sub = df[["datetime", feature, target]].dropna()
    if sub.empty:
        return pd.Series(dtype=float)

    bucket_means = []
    for _, g in sub.groupby("datetime"):
        if g[feature].nunique() < q:
            continue
        try:
            buckets = pd.qcut(g[feature], q, labels=False, duplicates="drop")
        except ValueError:
            continue
        g = g.assign(bucket=buckets)
        bucket_means.append(g.groupby("bucket")[target].mean())

    if not bucket_means:
        return pd.Series(dtype=float)

    combined = pd.concat(bucket_means, axis=1).mean(axis=1)
    combined.index = combined.index.astype(int)
    return combined.sort_index()


def plot_ic_heatmap(summary: pd.DataFrame, out_path: str) -> None:
    pivot = summary.pivot(index="feature", columns="horizon", values="mean_rank_ic")
    fig, ax = plt.subplots(figsize=(9, max(4, len(pivot) * 0.35)))
    im = ax.imshow(pivot.values, aspect="auto", cmap="coolwarm", vmin=-0.05, vmax=0.05)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([str(c) for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_xlabel("Horizon (intervals)")
    ax.set_ylabel("Indicator")
    ax.set_title("Mean Rank IC (Cross-Sectional)")
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_top_bar(summary: pd.DataFrame, horizon: int, out_path: str, top_n: int = 12) -> List[str]:
    sub = summary[summary["horizon"] == horizon].copy()
    sub = sub.sort_values("mean_rank_ic", ascending=False)
    top = sub.head(top_n)
    if top.empty:
        return []
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(top["feature"], top["mean_rank_ic"], color="#2b8cbe")
    ax.axhline(0, color="#333", linewidth=0.8)
    ax.set_title(f"Top Indicators by Mean Rank IC (H={horizon})")
    ax.set_ylabel("Mean Rank IC")
    ax.set_xticklabels(top["feature"], rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return top["feature"].tolist()


def plot_quantile_curve(curve: pd.Series, feature: str, horizon: int, out_path: str) -> None:
    if curve.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(curve.index + 1, curve.values, marker="o", color="#31a354")
    ax.axhline(0, color="#333", linewidth=0.8)
    ax.set_title(f"Quantile Return Curve: {feature} (H={horizon})")
    ax.set_xlabel("Quantile (1=Low, 5=High)")
    ax.set_ylabel("Avg Future Return")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    dates = [d.strip() for d in args.dates.split(",") if d.strip()]
    horizons = [int(h.strip()) for h in args.horizons.split(",") if h.strip()]

    files = []
    for d in dates:
        files.extend(list_snapshot_files(args.data_dir, d, args.max_files))

    if not files:
        raise SystemExit("No snapshot files found. Check --data-dir and --dates.")

    print(f"Loading {len(files)} snapshots...")
    df = load_snapshots(files)
    df = sample_codes(df, args.sample, args.seed)

    print("Computing indicators...")
    df, features = add_indicators(df)

    print("Computing targets...")
    targets = add_targets(df, horizons)

    print("Evaluating IC...")
    rows = []
    for feature in features:
        for h in horizons:
            target = f"fwd_ret_{h}"
            mean_ic, mean_rank_ic, coverage = mean_ic_by_time(df, feature, target)
            rows.append({
                "feature": feature,
                "horizon": h,
                "mean_ic": mean_ic,
                "mean_rank_ic": mean_rank_ic,
                "coverage": coverage,
            })

    summary = pd.DataFrame(rows).sort_values(["horizon", "mean_rank_ic"], ascending=[True, False])

    os.makedirs(args.out_dir, exist_ok=True)
    summary_path = os.path.join(args.out_dir, "indicator_ic_summary.csv")
    summary.to_csv(summary_path, index=False)

    heatmap_path = os.path.join(args.out_dir, "ic_heatmap.png")
    plot_ic_heatmap(summary, heatmap_path)

    bar_path = os.path.join(args.out_dir, "top_indicators.png")
    top_features = plot_top_bar(summary, args.plot_horizon, bar_path)

    if top_features:
        best = top_features[0]
        curve = quantile_return_curve(df, best, f"fwd_ret_{args.plot_horizon}")
        curve_path = os.path.join(args.out_dir, "quantile_curve.png")
        plot_quantile_curve(curve, best, args.plot_horizon, curve_path)

    print("Done.")
    print(f"Summary: {summary_path}")
    print(f"Heatmap: {heatmap_path}")
    print(f"Top chart: {bar_path}")


if __name__ == "__main__":
    main()
