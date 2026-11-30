"""ROC AUC versus AP for ridge at T=100 (dense grid, every noise ratio, 30 networks).

Same graphs, trajectories, noise and CV as tuning_and_ties.py; the recorded ridge AP must be
reproduced, which checks the refit. Writes results/roc_vs_ap/metrics.csv.
"""
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import network_recovery as nr  # noqa: E402
from tuning_and_ties import GRIDS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'roc_vs_ap'
LENGTH = 100

if __name__ == '__main__':
    nr.CONFIG.update(GRIDS)
    ref = {(int(r['seed']), float(r['noise'])): float(r['ap_ridge'])
           for r in csv.DictReader(open(ROOT / 'results' / 'tuning_and_ties' / 'metrics.csv')) if int(r['length']) == LENGTH}
    rows = []
    for seed in range(1001, 1031):
        a, truth, cov = nr.graph_system(seed, nr.CONFIG['nodes'], nr.CONFIG['edges'])
        clean = nr.simulate(a, cov, LENGTH, np.random.SeedSequence([seed, 20]))
        draw = np.random.default_rng(np.random.SeedSequence([seed, 40])).normal(size=clean.shape) * np.sqrt(np.diag(cov))
        mask = ~np.eye(len(a), dtype=bool)
        labels = truth[mask].astype(int)
        for noise in nr.CONFIG['noise_ratios']:
            a_hat, _, _ = nr.fit_model(clean + noise * draw, 'ridge')
            score = np.abs(a_hat[mask])
            rows.append(dict(seed=seed, noise=noise, ap=average_precision_score(labels, score),
                             roc_auc=roc_auc_score(labels, score), ap_recorded=ref[(seed, float(noise))]))
        print(f'seed {seed} done ({seed - 1000}/30)', flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    nr.write_csv(OUT / 'metrics.csv', rows)
    print('max |AP - recorded| =', max(abs(r['ap'] - r['ap_recorded']) for r in rows))
