"""Reference set shared by Study A and Study B, and the Study A data pools.

- 2048 scrambled Sobol recipes over (R1, R2) in the log-normalized box.
- One noise-free kMC trajectory per recipe up to 20 min (logged every 2 s), seed = recipe index + 1.
- Recipes 0 to 1023 -> Study A training pool: 5 log-uniform residence times each
  (nearest logged point), 5120 points, with one fixed set of noisy measurements.
  Recipes 1024 to 2047 -> Study A test set: 1000 recipes, one log-uniform residence time each.
- All logged points with tau in [0.1, 20] min of all recipes -> normalization ranges,
  true Pareto front (min F, max Rate) and maximum normalized hypervolume (Study B).

Outputs:
  reference/data/pool_train.csv, pool_test.csv, true_front.csv, reference_summary.json
  reference/big_data/trajectories.npz (large, not in the repository)
Run (from the benchmark folder): python -m reference.build_reference_set --procs 16
(about 12 min with 16 processes)
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import qmc

from kmc import virtual_reactor as reactor
from common.design_space import BOUNDS, compute_F, compute_rate, from_unit
from common.hypervolume import pareto_mask, normalized_hv

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
BIG = os.path.join(HERE, 'big_data')
N_RECIPES = 2048
N_TRAIN_RECIPES = 1024
TAU_PER_TRAIN_RECIPE = 5
N_TEST = 1000
TAU_END_S = 1200.0
LOGTIME_S = 2.0
TAU_MIN_S = BOUNDS['tau_min'][0] * 60.0
# Fixed upper end of the F scale. In the first seconds most RAFT agent is still unreacted and the
# kMC dispersity can reach 5 to 50, so the largest F says nothing about the region of interest.
# F = 1 means, for example, Mn on target with D = 2. Points with F > 1 add no hypervolume.
F_MAX_NORM = 1.0
D_ERROR_RANGE = 1.0     # Study A divides dispersity errors by the range 1 to 2 (the D at F = 1, Mn on target)


def recipes():
    U = qmc.Sobol(d=2, scramble=True, seed=2026).random(N_RECIPES)
    _, R1, R2 = from_unit(np.column_stack([np.zeros(N_RECIPES), U]))   # tau column unused
    return R1, R2


def one(args):
    i, R1, R2 = args
    cM, cI, _ = reactor.from_design(1.0, R1, R2)
    tr = reactor.run_trajectory(cM, cI, TAU_END_S, logtime=LOGTIME_S, seed=i + 1)
    return i, tr['t'], tr['X'], tr['Mn'], tr['D']


def nearest(t, tau_s):
    return int(np.nanargmin(np.abs(t - tau_s)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--procs', type=int, default=os.cpu_count())
    a = ap.parse_args()
    os.makedirs(BIG, exist_ok=True)
    R1, R2 = recipes()
    t0 = time.time()
    with Pool(a.procs) as pool:
        res = pool.map(one, [(i, R1[i], R2[i]) for i in range(N_RECIPES)], chunksize=4)
    print(f'{len(res)} trajectories in {time.time() - t0:.0f} s')
    res.sort(key=lambda r: r[0])
    # The kMC executes the one event that crosses the stop time, so the final time stamp can be
    # late by one event gap (seconds when [I] is low). The state is that at the stop time, so the
    # stamp is clipped.
    end_dev = np.array([r[1][-1] - TAU_END_S for r in res])
    assert len(res) == N_RECIPES and end_dev.min() > -1e-3 and end_dev.max() < 10.0
    for r in res:
        r[1][-1] = min(r[1][-1], TAU_END_S)
    # Logged times drift (next log = event time + 2 s), so lengths differ: pad with NaN
    L = max(len(r[1]) for r in res)

    def pad(j):
        A = np.full((N_RECIPES, L), np.nan)
        for r in res:
            A[r[0], :len(r[j])] = r[j]
        return A
    T, Xa, Mna, Da = pad(1), pad(2), pad(3), pad(4)
    np.savez_compressed(os.path.join(BIG, 'trajectories.npz'), R1=R1, R2=R2, t=T.astype(np.float32),
                        X=Xa.astype(np.float32), Mn=Mna.astype(np.float32), D=Da.astype(np.float32))
    build_outputs(DATA, T, Xa, Mna, Da, R1, R2)


def build_outputs(out_dir, T, Xa, Mna, Da, R1, R2):
    os.makedirs(out_dir, exist_ok=True)

    # Study B reference: every logged point inside the residence-time box
    rows = []
    for i in range(N_RECIPES):
        m = np.isfinite(T[i]) & (T[i] >= TAU_MIN_S - 1.0)
        tau = T[i][m] / 60.0
        rows.append(pd.DataFrame(dict(recipe=i, tau_min=tau, R1=R1[i], R2=R2[i], X=Xa[i][m],
                                      Mn=Mna[i][m], D=Da[i][m])))
    ref = pd.concat(rows, ignore_index=True)
    ref['F'] = compute_F(ref['Mn'], ref['D'])
    ref['Rate'] = compute_rate(ref['X'], ref['R2'], ref['tau_min'])
    ranges = dict(F_min=float(ref['F'].min()), F_max=F_MAX_NORM,
                  Rate_min=float(ref['Rate'].min()), Rate_max=float(ref['Rate'].max()))
    pm = pareto_mask(np.column_stack([ref['F'], -ref['Rate']]))
    front = ref[pm].sort_values('F')
    front.to_csv(os.path.join(out_dir, 'true_front.csv'), index=False)
    hv_max = normalized_hv(front['F'], front['Rate'], ranges)

    # Study A pools
    rng = np.random.default_rng(7)
    lo, hi = np.log(TAU_MIN_S), np.log(TAU_END_S)

    def sample(recipe_ids, k):
        out = []
        for i in recipe_ids:
            for _ in range(k):
                j = nearest(T[i], np.exp(rng.uniform(lo, hi)))
                out.append(dict(recipe=i, tau_min=T[i, j] / 60.0, R1=R1[i], R2=R2[i],
                                X=Xa[i, j], Mn=Mna[i, j], D=Da[i, j]))
        d = pd.DataFrame(out)
        d['F'] = compute_F(d['Mn'], d['D'])
        d['Rate'] = compute_rate(d['X'], d['R2'], d['tau_min'])
        return d

    train = sample(range(N_TRAIN_RECIPES), TAU_PER_TRAIN_RECIPE)
    test = sample(range(N_TRAIN_RECIPES, N_TRAIN_RECIPES + N_TEST), 1)
    nrng = np.random.default_rng(8)
    noisy = [reactor.measure(dict(X=r.X, Mn=r.Mn, D=r.D), nrng) for r in train.itertuples()]
    for k in ('X', 'Mn', 'D'):
        train[k + '_obs'] = [n[k] for n in noisy]
    train.to_csv(os.path.join(out_dir, 'pool_train.csv'), index=False)
    test.to_csv(os.path.join(out_dir, 'pool_test.csv'), index=False)

    n03, n04 = int((test['F'] < 0.3).sum()), int((test['F'] < 0.4).sum())
    roi = 0.3 if n03 >= 100 else 0.4      # region of interest: at least 100 test points
    # Study A divides each RMSE by these ranges: test-set range for X, Mn, Rate; fixed for F and D
    err = {k: float(test[k].max() - test[k].min()) for k in ('X', 'Mn', 'Rate')}
    err['F'] = F_MAX_NORM - ranges['F_min']
    err['D'] = D_ERROR_RANGE
    summary = dict(n_recipes=N_RECIPES, n_reference_points=len(ref), ranges=ranges,
                   F_max_observed=float(ref['F'].max()), error_ranges=err,
                   hv_max=hv_max, n_front=int(pm.sum()), best_F=float(ref['F'].min()),
                   n_train_pool=len(train), n_test=len(test),
                   test_F_below_0p3=n03, test_F_below_0p4=n04, roi_F_threshold=roi)
    with open(os.path.join(out_dir, 'reference_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
