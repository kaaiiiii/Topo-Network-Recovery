"""Does the signal per edge set how much data recovery takes?

For every condition we measure T90 (training length at which ridge reaches AP 0.9)
and compute, without fitting anything, a per-edge signal-to-noise ratio from the
population quantities of the observed process:

  x_{t+1} = A x_t + eps_t,  y_t = x_t + v_t,
  Sigma   = stationary covariance of x,   Sigma_y = Sigma + D (D: measurement noise),
  B       = A Sigma Sigma_y^{-1}            (population regression of y_{t+1} on y_t),
  r_i     = Var(y_{t+1,i}) - (B Sigma_y B^T)_ii   (residual variance of target i),
  z_ij    = B_ij^2 / (r_i [Sigma_y^{-1}]_jj).

With T transitions the squared t-statistic of edge j->i is about T z_ij, so if the
signal per edge sets the data needed, T90 should scale like 1 / z (slope -1 on a
log-log plot) for every topology and noise level alike.

Conditions: random G(n=100, m) with m in {300, 600, 900, 1200} at noise ratios
{0, 0.25, 0.75}; the six SNAP email-Eu-core departments with their degree-preserving
and size-matched random controls at noise ratio 0.25. Ten seeds each. Graphs,
weights, dynamics, noise streams, folds and the dense ridge grid match the other
scripts, so random m=300 reproduces length_sweep.py on shared lengths.
"""
import argparse
import hashlib
import sys
from pathlib import Path

import networkx as nx
import numpy as np
from joblib import Parallel, delayed, parallel_backend
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
import network_recovery as nr  # noqa: E402
import email_eu_core as ee  # noqa: E402
from length_sweep import t_target  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SETUP = dict(lengths=[100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000], seeds=nr.CONFIG['seeds'],
             random_edges=[300, 600, 900, 1200], random_noise=[0., .25, .75],
             departments=[4, 14, 1, 21, 15, 7], email_noise=.25,
             ridge_alphas=np.logspace(-2, 6, 33).tolist(), target_ap=.9)


def edge_signal(a, covariance, noise_ratio, truth):
    """Per-edge z_ij (see module docstring) for the true edges, and summaries."""
    sigma_y = covariance + np.diag((noise_ratio ** 2) * np.diag(covariance))
    precision = np.linalg.inv(sigma_y)
    b = a @ covariance @ precision
    residual = np.diag(sigma_y) - np.einsum('ij,jk,ik->i', b, sigma_y, b)
    z = b ** 2 / (residual[:, None] * np.diag(precision)[None, :])
    mask = truth & ~np.eye(len(a), dtype=bool)
    edges = z[mask]
    return dict(z_median=float(np.median(edges)), z_q10=float(np.quantile(edges, .1)),
                z_q25=float(np.quantile(edges, .25)), mean_edge_weight=float(a[mask].mean()))


def run_case(family, label, nodes, edges, noise, seed):
    nr.CONFIG['ridge_alphas'] = SETUP['ridge_alphas']        # set inside the worker
    with threadpool_limits(limits=1):
        a, truth, covariance = ee.system(edges, nodes, seed)
        clean = nr.simulate(a, covariance, max(SETUP['lengths']), np.random.SeedSequence([seed, 20]))
        draw = np.random.default_rng(np.random.SeedSequence([seed, 40])).normal(size=clean.shape)
        observed_all = clean + noise * draw * np.sqrt(np.diag(covariance))
        mask = ~np.eye(nodes, dtype=bool)
        labels = truth[mask].astype(int)
        aps = []
        for length in SETUP['lengths']:
            a_hat, _, info = nr.fit_model(observed_all[:length + 1], 'ridge')
            aps.append(float(average_precision_score(labels, np.abs(a_hat[mask]))))
        row = dict(family=family, condition=label, seed=seed, nodes=nodes, edges=len(edges), noise=noise,
                   t90=t_target(SETUP['lengths'], aps, SETUP['target_ap']), ap_max_length=aps[-1],
                   chance=float(labels.mean()), **edge_signal(a, covariance, noise, truth))
        row.update({f'ap_T{n}': v for n, v in zip(SETUP['lengths'], aps)})
    return row


def cases():
    out = []
    for m in SETUP['random_edges']:
        for noise in SETUP['random_noise']:
            for seed in SETUP['seeds']:
                edges = sorted(nx.gnm_random_graph(100, m, seed=seed, directed=True).edges)
                out.append(('random', f'random m={m} noise={noise:g}', 100, edges, noise, seed))
    ee.fetch()
    for dept in SETUP['departments']:
        nodes, email = ee.department_graph(dept)
        for seed in SETUP['seeds']:
            graphs = dict(email=email, degree=ee.degree_preserving(email, nodes, seed),
                          random=sorted(nx.gnm_random_graph(nodes, len(email), seed=seed, directed=True).edges))
            for topology, edges in graphs.items():
                out.append((f'email-{topology}', f'dept {dept} {topology}', nodes, edges, SETUP['email_noise'], seed))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--pilot', action='store_true', help='two cases only, for timing')
    args = parser.parse_args()
    out = ROOT / 'results' / ('signal_per_edge_pilot' if args.pilot else 'signal_per_edge')
    out.mkdir(parents=True, exist_ok=True)
    nr.dump(out / 'protocol.json', dict(setup=SETUP, code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    todo = cases()
    if args.pilot:
        todo = [todo[0], next(c for c in todo if c[0] == 'email-email')]
    with parallel_backend('loky', inner_max_num_threads=1):
        rows = Parallel(n_jobs=args.jobs)(delayed(run_case)(*c) for c in todo)
    nr.write_csv(out / 'metrics.csv', rows)
    print(f'Complete: {len(rows)} cases saved to {out}', flush=True)


if __name__ == '__main__':
    main()
