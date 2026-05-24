# Factors

## Overview

Three mathematical structures mined from arXiv:2603.14100, translated into quantitative factors, validated on 600519 (Kweichow Moutai) daily data 2015-2024.

## Factor Summary

### factor_box_count.py — Box-Counting Dimension D(t)
- **Idea**: price graph covering dimension deviates from 1 when trend breaks
- **Method**: 2D box-counting over rolling windows
- **Result**: ❌ IC=0.07, no predictive power
- **Reason**: D(t) measures roughness, not directional volatility expectation

### factor_tail_clustering.py — Tail Event Clustering
- **Idea**: 3σ returns cluster when market departs from equilibrium
- **Method**: inter-event interval CV + KS test against exponential
- **Result**: ⚠️ IC=0.30, but inverted sign (no clustering → higher vol)
- **Reason**: isolated tail events = trending regime (vol already high); clustered = post-discharge calm

### factor_hurst.py — Hurst Exponent H(t)
- **Idea**: persistence (H>0.5) implies continued volatility regime
- **Method**: R/S analysis over rolling windows
- **Result**: ✅ IC=0.21→0.24, monotonic horizon gradient, correct direction
- **Reason**: R/S directly captures the time-scale persistence that other methods approximate

## IC Comparison Table

| Factor | 5d | 10d | 20d | 40d | 60d |
|--------|-----|------|------|------|------|
| Box-Count D(t) | — | — | 0.072 | — | — |
| Tail Clust KS_p | — | — | 0.297 | — | — |
| Hurst H(t) | 0.150 | 0.194 | 0.208 | 0.225 | 0.241 |

## Usage

```bash
python factor_box_count.py --input ../data/600519_daily.csv --window 60 --output ../figures/dimension_plot.png
python factor_tail_clustering.py --input ../data/600519_daily.csv --window 250 --output ../figures/tail_clustering.png
python factor_hurst.py --input ../data/600519_daily.csv --window 250 --output ../figures/hurst_factor.png
```

## Data

600519 (Kweichow Moutai) daily data, 2015-01-05 to 2024-12-31, 2431 trading days.
Source: AKShare (Sina data provider via stock_zh_a_daily).