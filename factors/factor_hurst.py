#!/usr/bin/env python3
"""
Hurst Exponent & Instantaneous Frequency Factor

Theoretical grounding:
- Hurst H > 0.5: persistent (trending) → volatility tends to continue
- Hurst H < 0.5: anti-persistent (mean-reverting) → volatility reversal
- H ≈ 0.5: random walk (no memory)

This is a better "persistence → volatility" bridge than box-counting dimension.

Also computes instantaneous frequency bandwidth as a complementary signal.

Usage:
    python hurst_factor.py --input data/600519_daily.csv --window 250 --output figures/hurst_factor.png
"""

import numpy as np
import pandas as pd
import argparse
from pathlib import Path


def hurst_rs(series):
    """
    Compute Hurst exponent using Rescaled Range (R/S) method.
    
    H > 0.5: persistent (trending)
    H = 0.5: random walk
    H < 0.5: anti-persistent (mean-reverting)
    """
    n = len(series)
    if n < 20:
        return 0.5
    
    # Use log returns
    returns = np.diff(np.log(series))
    n_r = len(returns)
    
    # Compute R/S for different sub-period lengths
    max_k = min(n_r // 2, 256)
    min_k = max(10, n_r // 32)
    
    if min_k >= max_k:
        return 0.5
    
    ks = np.unique(np.logspace(np.log10(min_k), np.log10(max_k), 20).astype(int))
    ks = ks[ks >= min_k]
    ks = ks[ks <= max_k]
    
    if len(ks) < 3:
        return 0.5
    
    rs_values = []
    for k in ks:
        n_sub = n_r // k
        if n_sub < 1:
            continue
        rs_sub = []
        for i in range(n_sub):
            chunk = returns[i * k:(i + 1) * k]
            mean_chunk = np.mean(chunk)
            deviations = chunk - mean_chunk
            cum_dev = np.cumsum(deviations)
            R = np.max(cum_dev) - np.min(cum_dev)
            S = np.std(chunk, ddof=1)
            if S > 1e-12:
                rs_sub.append(R / S)
        if rs_sub:
            rs_values.append((k, np.mean(rs_sub)))
    
    if len(rs_values) < 3:
        return 0.5
    
    ks_arr = np.array([x[0] for x in rs_values], dtype=float)
    rs_arr = np.array([x[1] for x in rs_values])
    
    # Linear fit: log(R/S) = H * log(n) + const
    x = np.log10(ks_arr)
    y = np.log10(rs_arr)
    
    slope, intercept = np.polyfit(x, y, 1)
    
    # Clamp to reasonable range
    H = np.clip(slope, 0.0, 1.0)
    return H


def instantaneous_frequency_bandwidth(series, n_segments=10):
    """
    Compute instantaneous frequency bandwidth from FFT.
    
    Narrow bandwidth = dominant frequency (trending/periodic)
    Wide bandwidth = many frequencies (noisy/choppy)
    
    Returns:
        bw: normalized bandwidth (0-1, higher = more frequencies)
        dominant_freq: frequency of peak power
    """
    n = len(series)
    returns = np.diff(np.log(series))
    n_r = len(returns)
    
    # FFT
    fft_vals = np.fft.rfft(returns)
    power = np.abs(fft_vals) ** 2
    freqs = np.fft.rfftfreq(n_r)
    
    if len(power) < 3:
        return 0.5, 0.0
    
    # Skip DC component
    power = power[1:]
    freqs = freqs[1:]
    
    # Normalize power
    total_power = np.sum(power)
    if total_power < 1e-12:
        return 0.5, 0.0
    
    power_norm = power / total_power
    
    # Spectral centroid and bandwidth
    centroid = np.sum(freqs * power_norm)
    bandwidth = np.sqrt(np.sum(((freqs - centroid) ** 2) * power_norm))
    
    # Dominant frequency
    dominant_idx = np.argmax(power)
    dominant_freq = freqs[dominant_idx]
    
    # Normalize bandwidth to 0-1 range (max ~0.5 for Nyquist)
    bw_normalized = min(bandwidth / 0.25, 1.0)
    
    return bw_normalized, dominant_freq


def rolling_hurst(series, window=250, step=5):
    """Compute rolling Hurst exponent."""
    n = len(series)
    centers = []
    hursts = []
    
    for i in range(0, n - window + 1, step):
        window_data = series[i:i + window]
        H = hurst_rs(window_data)
        centers.append(i + window // 2)
        hursts.append(H)
    
    return np.array(centers), np.array(hursts)


def rolling_spectral(series, window=250, step=5):
    """Compute rolling spectral bandwidth."""
    n = len(series)
    centers = []
    bandwidths = []
    dom_freqs = []
    
    for i in range(0, n - window + 1, step):
        window_data = series[i:i + window]
        bw, df = instantaneous_frequency_bandwidth(window_data)
        centers.append(i + window // 2)
        bandwidths.append(bw)
        dom_freqs.append(df)
    
    return np.array(centers), np.array(bandwidths), np.array(dom_freqs)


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
    parser = argparse.ArgumentParser(description='Hurst & Spectral Factor Analysis')
    parser.add_argument('--input', type=str, required=True)
    parser.add_argument('--window', type=int, default=250)
    parser.add_argument('--step', type=int, default=5)
    parser.add_argument('--horizon', type=int, default=20)
    parser.add_argument('--output', type=str, default='figures/hurst_factor.png')
    args = parser.parse_args()
    
    df = pd.read_csv(args.input)
    print(f"Loaded {len(df)} rows from {args.input}")
    
    prices = df['close'].values
    
    # Rolling Hurst
    print(f"Computing rolling Hurst exponent (window={args.window})...")
    centers_h, hursts = rolling_hurst(prices, window=args.window, step=args.step)
    
    # Rolling spectral
    print("Computing rolling spectral bandwidth...")
    centers_s, bandwidths, dom_freqs = rolling_spectral(prices, window=args.window, step=args.step)
    
    # Future volatility
    print(f"Computing future volatility (horizon={args.horizon})...")
    vol_series = compute_future_volatility(prices, horizon=args.horizon)
    
    # Correlations
    vol_at_h = vol_series[centers_h]
    vol_at_s = vol_series[centers_s]
    
    valid_h = ~np.isnan(vol_at_h)
    valid_s = ~np.isnan(vol_at_s)
    
    if np.sum(valid_h) > 10:
        corr_h = np.corrcoef(hursts[valid_h], vol_at_h[valid_h])[0, 1]
        print(f"\nCorrelation H(t) vs future vol: r = {corr_h:.4f}")
    
    if np.sum(valid_s) > 10:
        corr_bw = np.corrcoef(bandwidths[valid_s], vol_at_s[valid_s])[0, 1]
        corr_df = np.corrcoef(dom_freqs[valid_s], vol_at_s[valid_s])[0, 1]
        print(f"Correlation bandwidth vs future vol: r = {corr_bw:.4f}")
        print(f"Correlation dominant_freq vs future vol: r = {corr_df:.4f}")
    
    # Multi-horizon IC
    print("\n--- Multi-horizon IC ---")
    for h in [5, 10, 20, 40, 60]:
        vol_h = compute_future_volatility(prices, horizon=h)
        vol_h_at = vol_h[centers_h]
        valid = ~np.isnan(vol_h_at)
        if np.sum(valid) > 10:
            ic_h = np.corrcoef(hursts[valid], vol_h_at[valid])[0, 1]
            ic_bw = np.corrcoef(bandwidths[valid], vol_h_at[valid])[0, 1]
            print(f"  Horizon {h:2d}d: IC(H)={ic_h:.4f}, IC(BW)={ic_bw:.4f}")
    
    # Also try short windows
    print("\n--- Short window analysis ---")
    for w in [60, 120]:
        centers_w, hursts_w = rolling_hurst(prices, window=w, step=args.step)
        vol_w = vol_series[centers_w]
        valid_w = ~np.isnan(vol_w)
        if np.sum(valid_w) > 10:
            ic_w = np.corrcoef(hursts_w[valid_w], vol_w[valid_w])[0, 1]
            print(f"  Window={w}: IC(H, 20d vol)={ic_w:.4f}, H range=[{hursts_w.min():.3f}, {hursts_w.max():.3f}]")
    
    # Plot
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    
    axes[0].plot(prices, 'b-', alpha=0.7)
    axes[0].set_ylabel('Price')
    axes[0].set_title('600519 Daily Close')
    
    axes[1].plot(centers_h, hursts, 'r-', alpha=0.8)
    axes[1].axhline(0.5, color='gray', linestyle='--', label='H=0.5 (random)')
    axes[1].axhline(0.6, color='orange', linestyle=':', label='H=0.6 (persistent)')
    axes[1].fill_between(centers_h, hursts, 0.5, where=hursts > 0.5, alpha=0.3, color='green', label='Trending')
    axes[1].fill_between(centers_h, hursts, 0.5, where=hursts < 0.5, alpha=0.3, color='red', label='Mean-reverting')
    axes[1].set_ylabel('Hurst H(t)')
    axes[1].set_ylim(0.2, 0.9)
    axes[1].legend(fontsize=8)
    axes[1].set_title(f'Rolling Hurst Exponent (window={args.window})')
    
    axes[2].plot(centers_s, bandwidths, 'm-', alpha=0.8)
    axes[2].set_ylabel('Spectral BW')
    axes[2].set_ylim(0, 1)
    axes[2].set_title('Spectral Bandwidth (high = noisy/choppy)')
    
    axes[3].plot(range(len(prices)), vol_series, 'g-', alpha=0.8)
    axes[3].set_ylabel('Future Vol (ann.)')
    axes[3].set_title(f'Future {args.horizon}-day Realized Volatility')
    
    plt.tight_layout()
    plt.savefig(args.output, dpi=150)
    print(f"\nFigure saved to {args.output}")
    
    # Summary
    print("\n=== Summary ===")
    print(f"Hurst range: [{hursts.min():.3f}, {hursts.max():.3f}]")
    print(f"Mean H: {hursts.mean():.3f}")
    print(f"Persistent episodes (H>0.6): {np.sum(hursts > 0.6)} / {len(hursts)}")
    print(f"Mean-reverting episodes (H<0.4): {np.sum(hursts < 0.4)} / {len(hursts)}")
    print(f"Bandwidth range: [{bandwidths.min():.3f}, {bandwidths.max():.3f}]")


if __name__ == '__main__':
    main()
