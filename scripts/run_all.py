#!/usr/bin/env python3
"""
Run all three factors and produce a combined comparison chart.
Usage: python scripts/run_all.py
"""

import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).parent.parent
DATA = BASE / 'data' / '600519_daily.csv'
FIGS = BASE / 'figures'

FACTORS = [
    {
        'name': 'Box-Counting Dimension',
        'script': BASE / 'factors' / 'factor_box_count.py',
        'output': FIGS / 'dimension_plot.png',
        'window': 60,
    },
    {
        'name': 'Tail Event Clustering',
        'script': BASE / 'factors' / 'factor_tail_clustering.py',
        'output': FIGS / 'tail_clustering.png',
        'window': 250,
    },
    {
        'name': 'Hurst Exponent',
        'script': BASE / 'factors' / 'factor_hurst.py',
        'output': FIGS / 'hurst_factor.png',
        'window': 250,
    },
]

def run_factor(cfg):
    print(f"\n{'='*60}")
    print(f"  Running: {cfg['name']}")
    print(f"{'='*60}")
    
    cmd = [
        sys.executable, '-u', str(cfg['script']),
        '--input', str(DATA),
        '--window', str(cfg['window']),
        '--output', str(cfg['output']),
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(BASE))
    print(result.stdout)
    if result.stderr:
        print("STDERR:", result.stderr[:500])
    return result.returncode

if __name__ == '__main__':
    if not DATA.exists():
        print("Data not found. Run scripts/pull_data.py first.")
        sys.exit(1)
    
    for cfg in FACTORS:
        ret = run_factor(cfg)
        if ret != 0:
            print(f"WARNING: {cfg['name']} exited with code {ret}")
    
    print("\nDone. Check figures/ for output.")