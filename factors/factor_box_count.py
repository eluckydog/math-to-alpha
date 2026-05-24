#!/usr/bin/env python3
"""
Local Dimension Factor — Rolling Box-Counting Dimension for Price Series

Reference: arXiv:2603.14100 (McCann, O'Brien, Rankin)
Core hypothesis: Local Hausdorff dimension deviates from 1 when trend fatigues.

D(t) ≈ 1: trend-dominated (smooth trajectory)
D(t) → 2: noise-dominated (random/discontinuous)

Usage:
    python local_dim_factor.py --input data/600519_daily.csv --window 250 --output figures/dimension_plot.png
"""

import numpy as np
import pandas as pd
import argparse
from pathlib import Path


def box_count_dimension_2d(series, epsilons=None, verbose=False):
    """
    2D box-counting dimension: cover (t, f(t)) graph with eps x eps squares.
    
    Returns:
        D: estimated dimension (slope of log(N) vs log(1/eps))
        R2: goodness of fit
    """
    n = len(series)
    if n < 10:
        return 1.0, 0.0
    
    t = np.arange(n, dtype=float) / (n - 1)
    ys = (series - np.min(series)) / (np.max(series) - np.min(series) + 1e-12)
    
    if epsilons is None:
        epsilons = np.logspace(np.log10(3.0 / n), np.log10(0.25), 25)
    
    counts = []
    for eps in epsilons:
        occupied = set()
        for i in range(n - 1):
            t0, t1 = t[i], t[i + 1]
            y0, y1 = ys[i], ys[i + 1]
            bx0, by0 = int(t0 / eps), int(y0 / eps)
            bx1, by1 = int(t1 / eps), int(y1 / eps)
            bmin_x, bmax_x = min(bx0, bx1), max(bx0, bx1)
            bmin_y, bmax_y = min(by0, by1), max(by0, by1)
            for bx in range(bmin_x, bmax_x + 1):
                for by in range(bmin_y, bmax_y + 1):
                    occupied.add((bx, by))
        counts.append(len(occupied))
    
    x = np.log(1.0 / epsilons)
    y = np.log(np.array(counts, dtype=float))
    mask = np.isfinite(x) & np.isfinite(y) & (np.array(counts) > 0)
    x, y = x[mask], y[mask]
    
    if len(x) < 5:
        return 1.0, 0.0
    
    slope, intercept = np.polyfit(x, y, 1)
    y_pred = slope * x + intercept
    rsq = 1 - np.sum((y - y_pred) ** 2) / np.sum((y - np.mean(y)) ** 2)
    
    return slope, rsq


def rolling_dimension(series, window=250, step=5):
    """
    Compute rolling box-counting dimension.
    
    Args:
        series: price series (np array)
        window: window size in points
        step: stride between windows
    
    Returns:
        dates: indices of window centers
        dims: estimated dimension for each window
        r2s: R2 for each fit
    """
    n = len(series)
    centers = []
    dims = []
    r2s = []
    
    for i in range(0, n - window + 1, step):
        window_data = series[i:i + window]
        D, R2 = box_count_dimension_2d(window_data)
        centers.append(i + window // 2)
        dims.append(D)
        r2s.append(R2)
    
    return np.array(centers), np.array(dims), np.array(r2s)


def compute_future_volatility(series, horizon=20):
    """
    Compute future realized volatility (std of returns over next horizon days).
    
    Returns:
        vol_series: volatility for each point (NaN for last horizon points)
    """
    returns = np.diff(np.log(series))
    n = len(series)
    vol = np.full(n, np.nan)
    
    for i in range(n - horizon - 1):
        future_returns = returns[i:i + horizon]
        vol[i] = np.std(future_returns) * np.sqrt(252)  # annualized
    
    return vol


def main():
    parser = argparse.ArgumentParser(description='Local Dimension Factor Analysis')
    parser.add_argument('--input', type=str, required=True, help='Input CSV file')
    parser.add_argument('--window', type=int, default=250, help='Window size (days)')
    parser.add_argument('--step', type=int, default=5, help='Stride between windows')
    parser.add_argument('--horizon', type=int, default=20, help='Future volatility horizon')
    parser.add_argument('--output', type=str, default='figures/dimension_plot.png', help='Output figure')
    args = parser.parse_args()
    
    # Load data
    df = pd.read_csv(args.input)
    print(f"Loaded {len(df)} rows from {args.input}")
    
    # Use close price
    prices = df['close'].values
    
    # Compute rolling dimension
    print(f"Computing rolling dimension (window={args.window}, step={args.step})...")
    centers, dims, r2s = rolling_dimension(prices, window=args.window, step=args.step)
    
    # Compute future volatility
    print(f"Computing future volatility (horizon={args.horizon} days)...")
    vol_series = compute_future_volatility(prices, horizon=args.horizon)
    
    # Align dimension with volatility
    vol_at_centers = vol_series[centers]
    
    # Correlation: D(t) vs future vol
    valid = ~np.isnan(vol_at_centers)
    if np.sum(valid) > 10:
        corr = np.corrcoef(dims[valid], vol_at_centers[valid])[0, 1]
        print(f"\nCorrelation D(t) vs future vol: r = {corr:.4f}")
    
    # Save results
    results = pd.DataFrame({
        'center_idx': centers,
        'dimension': dims,
        'r2': r2s,
        'future_vol': vol_at_centers
    })
    results.to_csv(Path(args.input).parent / 'dimension_results.csv', index=False)
    print(f"Results saved to dimension_results.csv")
    
    # Plot
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    
    # Price
    axes[0].plot(df['date'], prices, 'b-', alpha=0.7)
    axes[0].set_ylabel('Price')
    axes[0].set_title('600519 Daily Close')
    
    # Dimension
    dates = df['date'].values[centers]
    axes[1].plot(dates, dims, 'r-', alpha=0.8)
    axes[1].axhline(1.0, color='gray', linestyle='--', label='D=1 (trend)')
    axes[1].axhline(1.5, color='gray', linestyle=':', label='D=1.5 (BM)')
    axes[1].fill_between(dates, dims, 1.0, where=dims > 1.0, alpha=0.3, color='red')
    axes[1].set_ylabel('Local Dimension D(t)')
    axes[1].set_ylim(0.8, 2.0)
    axes[1].legend()
    axes[1].set_title(f'Rolling Box-Counting Dimension (window={args.window})')
    
    # Future volatility
    axes[2].plot(dates, vol_at_centers, 'g-', alpha=0.8)
    axes[2].set_ylabel('Future Vol (ann.)')
    axes[2].set_title(f'Future {args.horizon}-day Realized Volatility')
    
    plt.tight_layout()
    plt.savefig(args.output, dpi=150)
    print(f"Figure saved to {args.output}")
    
    # Summary statistics
    print("\n=== Summary ===")
    print(f"Dimension range: [{dims.min():.3f}, {dims.max():.3f}]")
    print(f"Mean D(t): {dims.mean():.3f}")
    print(f"Mean R2: {r2s.mean():.4f}")
    print(f"High-dimension episodes (D > 1.5): {np.sum(dims > 1.5)} / {len(dims)}")


if __name__ == '__main__':
    main()