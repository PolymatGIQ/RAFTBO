"""Study A: prediction error versus the number of training experiments n.

For each n and subset, an n-point Latin hypercube in the log-normalized box is drawn
(seed: n, subset) and each point is mapped to its nearest unused point of the training
pool, which gives stratified training subsets. The models train on the noisy pool values.
Errors are computed against the noise-free kMC values of the 1000-point test set.
The PCINN and NN ensembles use leave-one-out members.

Run (from the benchmark folder):
  python -m study_a.run_study_a                          (all n, 30 subsets, about 2 h on 14 processes)
  python -m study_a.run_study_a --ns 3 --subsets 1       (quick check)
Output: results/study_a_metrics.csv (one row per model, n and subset)
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import qmc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = os.path.join(ROOT, 'reference', 'data')
RES = os.path.join(ROOT, 'results')

MODELS = ('Analytical', 'GP-obj', 'GP-out', 'NN', 'PCINN')
OUTPUTS = ('X', 'Mn', 'D', 'F', 'Rate')
N_ALL = (3, 4, 5, 6, 8, 10, 12, 15, 20, 30)
COST = {'PCINN': 13.0, 'NN': 1.0, 'GP-out': 0.3, 'GP-obj': 0.2, 'Analytical': 0.1}   # job order only


def load():
    train = pd.read_csv(os.path.join(REF, 'pool_train.csv'))
    test = pd.read_csv(os.path.join(REF, 'pool_test.csv'))
    with open(os.path.join(REF, 'reference_summary.json')) as f:
        s = json.load(f)
    return train, test, s['roi_F_threshold'], s['error_ranges']


def pick_subset(U_pool, n, s):
    """Stratified subset: the nearest unused pool point to each Latin hypercube point."""
    L = qmc.LatinHypercube(d=3, seed=np.random.default_rng([n, s, 11])).random(n)
    used = np.zeros(len(U_pool), bool)
    idx = []
    for u in L:
        d = np.sum((U_pool - u) ** 2, axis=1)
        d[used] = np.inf
        j = int(np.argmin(d))
        used[j] = True
        idx.append(j)
    return np.array(idx)


def make_model(name, seed):
    if name == 'Analytical':
        from models.gp_surrogates import Analytical
        return Analytical()
    if name == 'GP-obj':
        from models.gp_surrogates import GPObj
        return GPObj(seed=seed)
    if name == 'GP-out':
        from models.gp_surrogates import GPOut
        return GPOut(seed=seed)
    from models.pcinn_ensemble import NetEnsemble
    return NetEnsemble(lam=0.0 if name == 'NN' else 0.1, seed=seed)


def job(args):
    name, n, s = args
    import torch
    torch.set_num_threads(1)
    from common.design_space import to_unit
    train, test, roi_thr, err_rng = load()
    U = to_unit(train['tau_min'], train['R1'], train['R2'])
    tr = train.iloc[pick_subset(U, n, s)]
    t0 = time.time()
    m = make_model(name, seed=1000 * n + s)
    m.fit(tr['tau_min'].values, tr['R1'].values, tr['R2'].values,
          tr['X_obs'].values, tr['Mn_obs'].values, tr['D_obs'].values)
    t_fit = time.time() - t0
    pr = m.predict(test['tau_min'].values, test['R1'].values, test['R2'].values)
    roi = test['F'].values < roi_thr
    row = dict(model=name, n=n, subset=s, t_fit=t_fit)
    for k in OUTPUTS:
        if k not in pr:
            continue
        y = test[k].values
        e = pr[k] - y
        row[f'rmse_{k}'] = np.sqrt(np.mean(e ** 2)) / err_rng[k]
        row[f'rmse_roi_{k}'] = np.sqrt(np.mean(e[roi] ** 2)) / err_rng[k]
        if k + '_lo1' in pr:
            for z in (1, 2):
                inside = (y >= pr[f'{k}_lo{z}']) & (y <= pr[f'{k}_hi{z}'])
                row[f'cov{z}_{k}'] = inside.mean()
                row[f'cov{z}_roi_{k}'] = inside[roi].mean()
    info = getattr(m, 'refit_info', None)
    if info:
        row.update({'refit_' + k: v for k, v in info.items()})
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--procs', type=int, default=14)
    ap.add_argument('--ns', type=int, nargs='*', default=list(N_ALL))
    ap.add_argument('--subsets', type=int, default=30)
    ap.add_argument('--models', nargs='*', default=list(MODELS))
    ap.add_argument('--out', default=os.path.join(RES, 'study_a_metrics.csv'))
    a = ap.parse_args()
    jobs = [(m, n, s) for m in a.models for n in a.ns for s in range(a.subsets)]
    jobs.sort(key=lambda j: -COST[j[0]] * j[1])   # longest jobs first
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    t0, rows = time.time(), []
    with Pool(a.procs) as pool:
        for i, r in enumerate(pool.imap_unordered(job, jobs)):
            rows.append(r)
            if (i + 1) % 20 == 0 or i + 1 == len(jobs):
                pd.DataFrame(rows).sort_values(['model', 'n', 'subset']).to_csv(a.out, index=False)
                print(f'{i + 1}/{len(jobs)} jobs, {time.time() - t0:.0f} s', flush=True)
    print(f'saved {a.out}')


if __name__ == '__main__':
    main()
