"""Bayesian optimization loop with the virtual reactor. Only the surrogate changes between strategies.

Start: 4 experiments from a random Latin hypercube in the log-normalized box (one per run seed).
Per iteration:
  1. 2000 candidates, uniform in the log-normalized box, seed (run seed, iteration).
     The same candidates are used by every strategy.
  2. S = N Thompson samples (networks: the N leave-one-out members; GPs: N joint posterior draws).
  3. Pareto set of each sample (min F, max Rate); the sets are pooled.
  4. Greedy pick of 2 candidates by hypervolume gain over the observed (noisy) front.
     Reference point: F = 1.1 x the largest observed F, Rate = 0.9 x the smallest observed Rate.
  5. Both picks are run in the kMC (one kMC seed per experiment), noise is added, data appended.
"""
import time

import numpy as np
from scipy.stats import qmc

from kmc import virtual_reactor as reactor
from common.design_space import from_unit, compute_F, compute_rate
from common.hypervolume import pareto_mask, greedy_pick

N_CAND = 2000
N_INIT = 4
N_ITER = 10
BATCH = 2
STRATEGIES = ('GP-obj', 'GP-out', 'NN', 'PCINN', 'Random')


def initial_design(seed):
    """Random 4-point Latin hypercube in the log-normalized box, different for every run seed."""
    return qmc.LatinHypercube(d=3, seed=np.random.default_rng([seed, 0, 5])).random(N_INIT)


def run_experiment(u, run_seed, exp_idx):
    """One virtual experiment at unit point u. The same (run seed, index) gives the same kMC and noise seeds."""
    tau, R1, R2 = (v[0] for v in from_unit(np.atleast_2d(u)))
    cM, cI, tau_s = reactor.from_design(tau, R1, R2)
    true = reactor.run_reaction(cM, cI, tau_s, seed=run_seed * 1000 + exp_idx + 1)
    noisy = reactor.measure(true, np.random.default_rng([run_seed, exp_idx, 2]))
    return dict(tau_min=tau, R1=R1, R2=R2,
                X=noisy['X'], Mn=noisy['Mn'], D=noisy['D'],
                F=float(compute_F(noisy['Mn'], noisy['D'])),
                Rate=float(compute_rate(noisy['X'], R2, tau)),
                X_true=float(true['X']), Mn_true=float(true['Mn']), D_true=float(true['D']),
                F_true=float(true['F']), Rate_true=float(true['Rate']))


def make_surrogate(name, seed):
    if name == 'GP-obj':
        from models.gp_surrogates import GPObj
        return GPObj(seed=seed)
    if name == 'GP-out':
        from models.gp_surrogates import GPOut
        return GPOut(seed=seed)
    if name in ('NN', 'PCINN'):
        from models.pcinn_ensemble import NetEnsemble
        return NetEnsemble(lam=0.0 if name == 'NN' else 0.1, seed=seed)
    raise ValueError(name)


def propose(name, data, run_seed, it):
    """Return (unit points (2, 3), info dict) for one iteration."""
    rng_c = np.random.default_rng([run_seed, it])
    U = rng_c.random((N_CAND, 3))
    if name == 'Random':
        return np.random.default_rng([run_seed, it, 3]).random((BATCH, 3)), {}
    tau, R1, R2 = from_unit(U)
    cols = {k: np.array([d[k] for d in data]) for k in ('tau_min', 'R1', 'R2', 'X', 'Mn', 'D', 'F', 'Rate')}
    N = len(data)
    t0 = time.time()
    sur = make_surrogate(name, seed=run_seed * 100 + it)
    sur.fit(cols['tau_min'], cols['R1'], cols['R2'], cols['X'], cols['Mn'], cols['D'])
    t_fit = time.time() - t0
    Fs, Rs = sur.thompson(tau, R1, R2, S=N, rng=np.random.default_rng([run_seed, it, 1]))
    pool_Y, pool_c = [], []
    for s in range(N):
        Y = np.column_stack([Fs[s], -Rs[s]])
        Y = np.nan_to_num(Y, nan=np.inf, posinf=np.inf, neginf=-np.inf)
        m = pareto_mask(Y)
        pool_Y.append(Y[m])
        pool_c.append(np.where(m)[0])
    pool_Y, pool_c = np.vstack(pool_Y), np.concatenate(pool_c)
    ref = np.array([1.1 * cols['F'].max(), -0.9 * cols['Rate'].min()])
    base = np.column_stack([cols['F'], -cols['Rate']])
    picked, gains = greedy_pick(pool_Y, pool_c, base, ref, BATCH)
    fallback = 0
    if len(picked) < BATCH:     # no hypervolume gain left: fill with random distinct candidates
        rest = np.setdiff1d(np.arange(N_CAND), picked)
        extra = np.random.default_rng([run_seed, it, 4]).choice(rest, BATCH - len(picked), replace=False)
        fallback = len(extra)
        picked += [int(e) for e in extra]
    info = dict(t_fit=t_fit, pool=len(pool_c), gains=gains, fallback=fallback)
    if getattr(sur, 'refit_info', None):
        info.update({'refit_' + k: v for k, v in sur.refit_info.items()})
    return U[picked], info


def run_bo(name, run_seed, n_iter=N_ITER, verbose=False):
    """One optimization run. Returns a list of experiment dicts (initial experiments included)."""
    data = []
    for i, u in enumerate(initial_design(run_seed)):
        d = run_experiment(u, run_seed, i)
        d.update(strategy=name, seed=run_seed, iteration=0, exp=i)
        data.append(d)
    for it in range(1, n_iter + 1):
        t0 = time.time()
        Unew, info = propose(name, data, run_seed, it)
        for u in Unew:
            d = run_experiment(u, run_seed, len(data))
            d.update(strategy=name, seed=run_seed, iteration=it, exp=len(data), **info)
            d['gains'] = ';'.join(f'{g:.4g}' for g in info.get('gains', []))
            data.append(d)
        if verbose:
            print(f'{name} seed {run_seed} iteration {it}: N = {len(data)} '
                  f'({time.time() - t0:.1f} s), best F = {min(x["F_true"] for x in data):.3f}', flush=True)
    return data
