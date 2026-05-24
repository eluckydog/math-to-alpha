#!/usr/bin/env python3
"""
Tail Event Clustering Factor — from arXiv:2603.14100 (Singularities are discrete in equilibrium)

Core insight: Under equilibrium, singularities (3-sigma events) are isolated and don't cluster.
When they start clustering = departure from equilibrium = warning signal.

Implementation:
1. Identify 3-sigma return events
2. Compute inter-event intervals
3. Test for clustering (Poisson process has exponential intervals; clustering = power-law)
4. Rolling clustering score → future volatility IC

Usage:
    python tail_clustering_factor.py --input data/600519_daily.csv --window 250 --output figures/tail_clustering.png
"""

import numpy as np
import pandas as pd
import argparse
from pathlib import Path
from scipy import stats


def identify_tail_events(returns, n_sigma=3.0):
    """Identify returns exceeding n_sigma standard deviations."""
    mu = np.mean(returns)
    sigma = np.std(returns)
    threshold = n_sigma * sigma
    is_tail = np.abs(returns - mu) > threshold
    return is_tail


def clustering_score(intervals):
    """
    Compute clustering score for a set of inter-event intervals.
    
    Under Poisson (no clustering): intervals ~ Exponential → CV ≈ 1
    Under clustering: CV > 1, intervals overdispersed
    
    Also compute Kolmogorov-Smirnov test against Exponential.
    
    Returns:
        cv: coefficient of variation (std/mean)
        ks_p: KS test p-value vs Exponential (low = clustered)
        cv_ratio: CV / 1.0 (Poisson baseline)
    """
    if len(intervals) < 3:
        return 1.0, 1.0, 1.0  # insufficient data, assume Poisson
    
    cv = np.std(intervals) / (np.mean(intervals) + 1e-12)
    
    # KS test against exponential with same mean
    try:
        ks_stat, ks_p = stats.kstest(intervals, 'expon', args=(0, np.mean(intervals)))
    except Exception:
        ks_p = 1.0
    
    cv_ratio = cv / 1.0  # Poisson has CV=1
    
    return cv, ks_p, cv_ratio


def rolling_tail_clustering(returns, window=250, step=5, n_sigma=3.0):
    """
    Compute rolling tail event clustering score.
    
    Returns:
        centers: window center indices
        cvs: coefficient of variation of inter-event intervals
        ks_ps: KS test p-values (low = clustered = alarming)
        cv_ratios: CV / 1.0 (>1 = overdispersed = clustered)
        n_events: number of tail events per window
    """
    n = len(returns)
    centers = []
    cvs = []
    ks_ps = []
    cv_ratios = []
    n_events = []
    
    for i in range(0, n - window + 1, step):
        window_returns = returns[i:i + window]
        is_tail = identify_tail_events(window_returns, n_sigma=n_sigma)
        
        tail_indices = np.where(is_tail)[0]
        
        if len(tail_indices) >= 2:
            intervals = np.diff(tail_indices).astype(float)
            cv, ks_p, cv_ratio = clustering_score(intervals)
        else:
            cv, ks_p, cv_ratio = 0.0, 1.0, 0.0  # no clustering detectable
        
        centers.append(i + window // 2)
        cvs.append(cv)
        ks_ps.append(ks_p)
        cv_ratios.append(cv_ratio)
        n_events.append(len(tail_indices))
    
    return (np.array(centers), np.array(cvs), np.array(ks_ps), 
            np.array(cv_ratios), np.array(n_events))


def compute_future_volatility(series, horizon=20):
    """Compute future realized volatility (annualized)."""
    returns = np.diff(np.log(series))
    n = len(series)
    vol = np.full(n, np.nan)
    for i in range(n - horizon - 1):
        future_returns = returns[i:i + horizon]
        vol[i] = np.std(future_returns) * np.sqrt(252)
    return vol


def main():
    parser = argparse.ArgumentParser(description='Tail Event Clustering Factor')
    parser.add_argument('--input', type=str, required=True)
    parser.add_argument('--window', type=int, default=250)
    parser.add_argument('--step', type=int, default=5)
    parser.add_argument('--horizon', type=int, default=20)
    parser.add_argument('--n_sigma', type=float, default=3.0)
    parser.add_argument('--output', type=str, default='figures/tail_clustering.png')
    args = parser.parse_args()
    
    df = pd.read_csv(args.input)
    print(f"Loaded {len(df)} rows from {args.input}")
    
    prices = df['close'].values
    returns = np.diff(np.log(prices))
    
    # Compute rolling tail clustering
    print(f"Computing tail clustering (window={args.window}, n_sigma={args.n_sigma})...")
    centers, cvs, ks_ps, cv_ratios, n_events = rolling_tail_clustering(
        returns, window=args.window, step=args.step, n_sigma=args.n_sigma)
    
    # Future volatility
    vol_series = compute_future_volatility(prices, horizon=args.horizon)
    vol_at_centers = vol_series[centers]
    
    # Correlations
    valid = ~np.isnan(vol_at_centers)
    if np.sum(valid) > 10:
        corr_cv = np.corrcoef(cvs[valid], vol_at_centers[valid])[0, 1]
        corr_ks = np.corrcoef(ks_ps[valid], vol_at_centers[valid])[0, 1]
        corr_n = np.corrcoef(n_events[valid], vol_at_centers[valid])[0, 1]
        print(f"\nCorrelation CV vs future vol: r = {corr_cv:.4f}")
        print(f"Correlation KS_p vs future vol: r = {corr_ks:.4f}")
        print(f"Correlation n_events vs future vol: r = {corr_n:.4f}")
    
    # Also try 2-sigma for more events
    print("\n--- Also testing 2-sigma threshold ---")
    centers2, cvs2, ks_ps2, cv_ratios2, n_events2 = rolling_tail_clustering(
        returns, window=args.window, step=args.step, n_sigma=2.0)
    vol_at2 = vol_series[centers2]
    valid2 = ~np.isnan(vol_at2)
    if np.sum(valid2) > 10:
        corr_cv2 = np.corrcoef(cvs2[valid2], vol_at2[valid2])[0, 1]
        corr_n2 = np.corrcoef(n_events2[valid2], vol_at2[valid2])[0, 1]
        print(f"2-sigma: r(CV, vol) = {corr_cv2:.4f}, r(n_events, vol) = {corr_n2:.4f}")
    
    # Plot
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    
    # Price
    axes[0].plot(prices, 'b-', alpha=0.7)
    axes[0].set_ylabel('Price')
    axes[0].set_title('600519 Daily Close')
    
    # CV ratio (clustering intensity)
    axes[1].plot(centers, cv_ratios, 'r-', alpha=0.8)
    axes[1].axhline(1.0, color='gray', linestyle='--', label='Poisson (CV=1)')
    axes[1].set_ylabel('CV ratio')
    axes[1].legend()
    axes[1].set_title(f'Tail Event Clustering Score (window={args.window}, {args.n_sigma}-sigma)')
    
    # KS p-value (low = clustered)
    axes[2].plot(centers, ks_ps, 'm-', alpha=0.8)
    axes[2].axhline(0.05, color='red', linestyle='--', label='p=0.05')
    axes[2].set_ylabel('KS p-value')
    axes[2].legend()
    axes[2].set_title('Poisson Departure (low p = clustered)')
    
    # Future vol
    axes[3].plot(range(len(prices)), vol_series, 'g-', alpha=0.8)
    axes[3].set_ylabel('Future Vol (ann.)')
    axes[3].set_title(f'Future {args.horizon}-day Realized Volatility')
    
    plt.tight_layout()
    plt.savefig(args.output, dpi=150)
    print(f"\nFigure saved to {args.output}")
    
    # Summary
    print("\n=== Summary ===")
    print(f"CV ratio range: [{cv_ratios.min():.3f}, {cv_ratios.max():.3f}]")
    print(f"Mean CV ratio: {cv_ratios.mean():.3f}")
    print(f"Windows with clustering (KS p<0.05): {np.sum(ks_ps < 0.05)} / {len(ks_ps)}")
    print(f"Mean tail events per window: {n_events.mean():.1f}")


if __name__ == '__main__':
    main()
