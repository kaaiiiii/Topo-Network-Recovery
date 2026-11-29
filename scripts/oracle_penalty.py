"""What does tuning for prediction cost recovery?

For linear diffusion at T=1000 and each noise ratio, refit ridge and the Lasso on all
training data at every penalty of the dense grid and record AP. The oracle penalty
maximizes AP in hindsight (it uses the true edges, so it is a diagnostic, not a method).
The CV-selected penalty comes from tuning_and_ties.py; its AP on this curve must match
the AP recorded there, which checks that the refits are identical.
Each network is saved as soon as it finishes, and progress is printed.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
import network_recovery as nr  # noqa: E402
from tuning_and_ties import GRIDS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'oracle_penalty'
LENGTH = 1000


def ap_curve(observed, truth, method):
    x, y = observed[:-1], observed[1:]
    scaler = StandardScaler().fit(x)
    xs = scaler.transform(x)
    mask = ~np.eye(len(truth), dtype=bool)
    labels = truth[mask].astype(int)
    curve = {}
    for alpha in GRIDS[f'{method}_alphas']:
        if method == 'ridge':
            model = Ridge(alpha=alpha, solver='cholesky')
        else:
            model = Lasso(alpha=alpha, max_iter=nr.CONFIG['lasso_max_iter'], tol=nr.CONFIG['lasso_tol'],
                          precompute=True, selection='cyclic')
        model.fit(xs, y)
        a_hat = model.coef_ / scaler.scale_[None, :]
        curve[alpha] = float(average_precision_score(labels, np.abs(a_hat[mask])))
    return curve


def run(seed):
    record = OUT / f'seed_{seed}.json'
    if record.exists():
        return json.loads(record.read_text())
    rows = []
    with threadpool_limits(limits=1):
        a, truth, cov = nr.graph_system(seed, nr.CONFIG['nodes'], nr.CONFIG['edges'])
        clean = nr.simulate(a, cov, LENGTH, np.random.SeedSequence([seed, 20]))
        draw = np.random.default_rng(np.random.SeedSequence([seed, 40])).normal(size=clean.shape) * np.sqrt(np.diag(cov))
        for noise in nr.CONFIG['noise_ratios']:
            observed = clean + noise * draw
            for method in ['ridge', 'lasso']:
                curve = ap_curve(observed, truth, method)
                rows.append(dict(seed=seed, noise=noise, method=method, curve={str(k): v for k, v in curve.items()}))
    nr.dump(record, rows)
    print(f'seed {seed} done', flush=True)
    return rows


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    pieces = Parallel(n_jobs=2)(delayed(run)(s) for s in nr.CONFIG['seeds'])
    cv = {(r['seed'], float(r['noise'])): r for r in csv.DictReader(open(ROOT / 'results' / 'tuning_and_ties' / 'metrics.csv'))
          if int(r['length']) == LENGTH}
    out = []
    for piece in pieces:
        for row in piece:
            curve = {float(k): v for k, v in row['curve'].items()}
            ref = cv[(str(row['seed']), float(row['noise']))]
            alpha_cv = float(ref[f"{row['method']}_alpha"])
            alpha_or = max(curve, key=curve.get)
            out.append(dict(seed=row['seed'], noise=row['noise'], method=row['method'], alpha_cv=alpha_cv,
                            alpha_oracle=alpha_or, ap_cv_curve=curve[alpha_cv], ap_cv_recorded=float(ref[f"ap_{row['method']}"]),
                            ap_oracle=curve[alpha_or]))
    nr.write_csv(OUT / 'metrics.csv', out)
    print('Complete', flush=True)
