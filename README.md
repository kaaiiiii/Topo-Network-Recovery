# Recovering networks from dynamics

ESE 5420 final project, Topic 7: recover a sparse directed network from observed
node-state time series, and measure how observation length, noise and knowledge
of the dynamics affect recovery.

The final report asks what sets how much data it takes to recover a directed
network. Its main results use 30 random 100-node, 300-edge networks for linear
diffusion, six real email-network topologies, 300 networks for the per-edge
signal, and ten networks for SIS dynamics.

## Main results (final report)

| Question | Result |
| --- | --- |
| Baseline (T=1000, noise ratio 0.25, 30 networks) | Ridge AP 0.944 [0.939, 0.948]; Lasso 0.954 [0.950, 0.958]; completely ranked Lasso 0.956. Test RMSE: ridge 1.095, Lasso 1.062, persistence 1.384. |
| Data needed to reach AP 0.9 (ridge, T90) | 606 transitions without noise, 687 at noise ratio 0.25, 1,562 at 0.75. The completely ranked Lasso needs 7-13% less. |
| Real topologies (SNAP email-Eu-core) | 1.9 to 3.3 times as much data as size-matched random graphs, and about as much as degree-preserving rewirings, under our spectral normalization. |
| Per-edge signal z | Across 300 networks, T90 scales as z^-0.79 (R^2 = 0.97). |
| Noisy SIS dynamics | Ridge and the Lasso on raw states stay below AP 0.9 even with 80 trajectories. The model-based Lasso reaches it at low noise; local-polynomial smoothing plus the known equation reaches it in all settings but one. |

Intervals are 95% bootstrap intervals over independent networks.

## Reproduce the final report

Raw outputs go to the ignored `results/` directory. The email experiments
download the SNAP email-Eu-core data on first use. Run from the repository root:

```powershell
# Linear diffusion (30 networks): dense grids, test RMSE, oracle penalty, ROC vs AP.
python scripts/tuning_and_ties.py --jobs 4
python scripts/dense_rmse.py
python scripts/oracle_penalty.py
python scripts/roc_vs_ap.py

# Real topologies: the six departments with at least 50 members.
foreach ($d in 4, 14, 1, 21, 15, 7) { python scripts/email_eu_core.py --department $d --jobs 4 }

# Per-edge signal (300 networks).
python scripts/signal_per_edge.py --jobs 4

# SIS data sweep.
python scripts/sis_recovery.py --jobs 4
python scripts/sis_data_sweep.py --jobs 4

# Seven-value-grid baseline.
python scripts/network_recovery.py --jobs 4

# Figures and LaTeX tables for the report.
python scripts/make_draft_figures.py
```

`make_draft_figures.py` writes `results/draft/` (figures and `tables.tex`).

## Early experiments (checkpoint)

These four experiments use ten 100-node, 300-edge networks and the original
seven-value penalty grids:

| Experiment | Estimators | Completed fits | Results |
| --- | --- | ---: | --- |
| Noisy linear diffusion | Ridge baseline; Lasso comparison | 180 | [Linear baseline](reference_results/baseline/) |
| Nonlinear SIS dynamics | Raw-state Lasso and ridge | 120 | [SIS comparison](reference_results/sis/) |
| Known SIS dynamics | Nonnegative sparse regression | 60 additional | [Model-based Lasso comparison](reference_results/sis_aware/) |
| Local polynomial preprocessing | Smoothed-state and derivative regression | 60 additional | [Local polynomial comparison](reference_results/sis_local_poly/) |

PNG figures and CSV tables can be viewed directly on GitHub.

![True and recovered networks, without measurement noise](reference_results/sis_aware/network_example.png)

### Findings

- **More observations help the ridge baseline.** At measurement-noise ratio
  0.25, ridge's mean edge average precision (AP) increases from 0.306 at 100
  transitions to 0.715 at 300 and 0.942 at 1000. The Lasso comparison reaches
  0.917 at 1000 transitions while predicting better (test RMSE 1.070 vs 1.095).
- **Good predictions do not guarantee network recovery.** For noiseless SIS
  at spreading strength 3, raw-state Lasso's mean AP is 0.438, while its test
  RMSE is only 0.153 times the persistence predictor's RMSE.
- **Knowing the SIS equation helps in the noiseless setting.** The Model-based Lasso
  estimator achieves AP=1 in all 30 noiseless conditions. With measurement noise,
  it does not consistently outperform raw-state Lasso.
- **Local polynomial preprocessing improves recovery with measurement noise.**
  Window selection and derivative estimation substantially improve edge AP across all three spreading strengths.

Mean AP across ten graphs, with measurement-noise SD 0.02:

| SIS spreading strength | Raw-state Lasso | Model-based Lasso | Local polynomial + model-based Lasso |
| --- | ---: | ---: | ---: |
| 0.8 | 0.038 | 0.039 | **0.390** |
| 1.5 | 0.083 | 0.062 | **0.637** |
| 3 | 0.144 | 0.160 | **0.710** |

Local polynomial preprocessing jointly selects the smoothing window and L1 penalty
using five trajectory folds. Paired 95% intervals on its AP gain over Model-based Lasso are:

- β=0.8: +0.350 [+0.315, +0.381].
- β=1.5: +0.574 [+0.557, +0.592].
- β=3: +0.550 [+0.531, +0.573].

These intervals resample ten paired graph/trajectory realizations.
The Model-based Lasso estimator knows the dynamics and rates and imposes nonnegative
weights. SIS states are mean-field infection probabilities.

![Network recovery with measurement noise](reference_results/sis_local_poly/network_example_noisy.png)

### Reproduce the early experiments

The reference environment is Python 3.13.13 with the versions in
[requirements.txt](requirements.txt). Run commands from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v

# 1. Generate and evaluate the linear experiment.
python scripts/network_recovery.py --jobs 4
python scripts/make_report.py

# 2. Generate SIS observations and fit the raw-state baselines.
python scripts/sis_recovery.py --jobs 4
python scripts/sis_report.py

# 3. Reuse those SIS observations for the model-aware estimator.
python scripts/sis_aware.py --jobs 4
python scripts/sis_aware_report.py

# 4. Select local polynomial preprocessing within training trajectories.
python scripts/sis_local_poly.py --jobs 4
python scripts/sis_local_poly_report.py
```

On macOS/Linux, activate with `source .venv/bin/activate`; the remaining commands
are identical. Use `--jobs 1` to limit parallel CPU use. Nineteen unit tests cover
simulation, edge direction, validation separation, solver equivalence and the
Model-based Lasso regression algebra, local polynomial derivatives and QP refinement.

## Repository contents

```text
scripts/             Experiment runners and figure/table generators
tests/               Unit tests
reference_results/   Reference figures, metrics and provenance
docs/EXPERIMENTS.md   Detailed methods and experimental results
requirements.txt     Pinned numerical dependencies
```

The course manuscript and proposal draft are maintained in a separate Overleaf
repository. They are not part of this code repository.

## Methods and references

Read [the detailed experiment notes](docs/EXPERIMENTS.md) for parameters,
validation, uncertainty and convergence checks. The linear
experiment uses ridge regression as the baseline, tuned by time-ordered
cross-validation, with the course guide's Lasso regression as the comparison.
The Model-based Lasso extension
uses model-based identification with nonnegative sparse regression.

- [Shahrampour and Preciado: topology identification via power spectral analysis](https://arxiv.org/abs/1308.2248).
- [Becker et al.: Wilson–Cowan network identification by inverse transformations](https://www.ieeespmb.org/2016/papers/l04_03.pdf).
- [Prasse and Van Mieghem: network reconstruction for NIMFA processes](https://arxiv.org/abs/1811.06741).
