"""Test RMSE of the dense-grid ridge and Lasso fits at T=1000, noise ratio 0.25.

Same graphs, trajectories, test trajectories, folds and dense grids as tuning_and_ties.py;
only the fitted models' one-step prediction error on the independent test trajectory is
added. Each network is saved as soon as it finishes.
"""
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
import network_recovery as nr  # noqa: E402
from tuning_and_ties import GRIDS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'dense_rmse'
LENGTH, NOISE = 1000, .25


def run(seed):
    record = OUT / f'seed_{seed}.json'
    if record.exists():
        return json.loads(record.read_text())
    nr.CONFIG.update(GRIDS)
    with threadpool_limits(limits=1):
        a, truth, cov = nr.graph_system(seed, nr.CONFIG['nodes'], nr.CONFIG['edges'])
        clean = nr.simulate(a, cov, LENGTH, np.random.SeedSequence([seed, 20]))
        test_clean = nr.simulate(a, cov, nr.CONFIG['test_steps'], np.random.SeedSequence([seed, 30]))
        sigma = np.sqrt(np.diag(cov))
        noise = np.random.default_rng(np.random.SeedSequence([seed, 40])).normal(size=clean.shape) * sigma
        test_noise = np.random.default_rng(np.random.SeedSequence([seed, 50])).normal(size=test_clean.shape) * sigma
        observed, test = clean + NOISE * noise, test_clean + NOISE * test_noise
        mask = ~np.eye(len(a), dtype=bool)
        row = dict(seed=seed, persistence_rmse=float(np.sqrt(np.mean((test[1:] - test[:-1]) ** 2))))
        for method in ['ridge', 'lasso']:
            a_hat, intercept, info = nr.fit_model(observed, method)
            row[f'{method}_alpha'] = info['alpha']
            row[f'{method}_ap'] = float(average_precision_score(truth[mask].astype(int), np.abs(a_hat[mask])))
            row[f'{method}_test_rmse'] = float(np.sqrt(np.mean((test[:-1] @ a_hat.T + intercept - test[1:]) ** 2)))
    nr.dump(record, row)
    print(f'seed {seed} done', flush=True)
    return row


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    rows = Parallel(n_jobs=2)(delayed(run)(s) for s in nr.CONFIG['seeds'])
    nr.write_csv(OUT / 'metrics.csv', rows)
    print('Complete', flush=True)
