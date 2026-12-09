# In silico benchmark: PCINN versus data-driven surrogates in a virtual RAFT reactor

This folder holds the code and the summary results of the in silico benchmark in the
Supporting Information. A kinetic Monte Carlo (kMC) model of the RAFT polymerization of
methyl methacrylate (MMA) in toluene (AIBN, 90 °C, [RAFT]0 = 0.13 M) serves as a virtual
reactor. Two studies compare the physics-constrained neural network (PCINN) with
data-driven surrogates:

- **Study A** measures the prediction error of each surrogate on 1000 test points as a
  function of the number of training experiments (n = 3 to 30, 30 training subsets per n).
- **Study B** runs Bayesian optimization (BO) in the virtual reactor with each surrogate
  (4 initial experiments + 10 iterations of 2, 30 paired seeds) and compares the hypervolume.

Surrogates: PCINN (derivative weight λ = 0.1), NN (the same network with λ = 0),
GP-out (Gaussian processes on X, Mn and Đ), GP-obj (Gaussian processes on F and Rate),
the refitted analytical model (Study A only) and random selection (Study B only).

## Layout

| Folder | Content |
|---|---|
| `kmc/` | kMC simulator (`kmc_raft.py`) and the virtual reactor (`virtual_reactor.py`): X, Mn, Đ, objectives, measurement noise |
| `models/` | analytical kinetic model and its refit, PCINN and NN ensembles, Gaussian process surrogates |
| `common/` | design space and objectives, hypervolume, figure style |
| `reference/` | reference-set builder and its outputs in `reference/data/` (training pool, test set, true Pareto front, ranges) |
| `study_a/` | Study A run and figures |
| `study_b/` | BO loop, Study B run and analysis |
| `results/` | metrics of the runs reported in the Supporting Information, summary tables and figures |

The analytical kinetic model (`models/kinetic_model.py`, `models/model_constants.py`) and the
PCINN (`models/pcinn_ensemble.py`) mirror the code of the paper. The only changes are that the
model constants are passed in as a parameter dict and that each ensemble member gets its own
random seed. The constants are set for MMA in toluene. The starting values of Ctr, f and fc
differ from the kMC values on purpose, so the refit has to find them from the data.

## Installation

Python 3.13 was used. From this folder:

```
python -m venv .venv
.venv/Scripts/activate        (Windows; on Linux or macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

## Running

All commands run from this folder. Each run uses one process per job (14 by default, `--procs`).

```
python -m reference.build_reference_set      # rebuilds reference/data, not needed to run the studies (about 12 min on 16 processes)
python -m study_a.run_study_a                # Study A, about 2 h on 14 processes
python -m study_a.plot_study_a               # Study A figures and summary table
python -m study_b.run_study_b                # Study B, about 2.5 h on 14 processes (PCINN runs take about 1 h each)
python -m study_b.analyze_study_b            # Study B summary, table and figure
```

Quick checks:

```
python -m study_a.run_study_a --ns 3 --subsets 1 --out results/check_study_a.csv
python -m study_b.run_study_b --seeds 0 --iters 1 --name check
```

All random seeds are fixed, so the runs repeat the results in `results/`. The kMC
trajectories of the reference set (about 200 MB) are not included; `reference.build_reference_set`
writes them to `reference/big_data/`. The files in `reference/data/` are enough for both studies.

## Results

- `results/study_a_metrics.csv`: one row per model, n and training subset. Errors are root
  mean square errors against the noise-free kMC values, divided by a range: the test-set range
  for X, Mn and Rate, 1 − F_min for F and 1 (the range 1 to 2) for Đ. `roi` columns use the
  region of interest (test points with F < 0.4). `cov1` and `cov2` columns give the share of
  test points inside the predicted ±1σ and ±2σ bands.
- `results/study_a_summary.csv`: median and interquartile range of each metric per model and n.
- `results/study_b_experiments.csv`: every experiment of every BO run (noisy and noise-free values).
- `results/study_b_hv.csv`, `study_b_summary.txt`, `study_b_table.csv`: hypervolume curves and summaries.
- `results/figures/`: PNG (300 dpi). `study_a_error_vs_n` and `study_b_hv_vs_n` are the
  figures of the Supporting Information; `study_a_coverage_vs_n` shows the coverage of the
  uncertainty bands.

## Credit and license

The kMC simulator (`kmc/kmc_raft.py`) was written by Dr. Nicholas Ballard. Its header lists the
changes made for this benchmark.

This work is licensed under the Creative Commons Attribution-NonCommercial-NoDerivatives 4.0
International License (CC BY-NC-ND 4.0). See `LICENSE` in the repository root.
