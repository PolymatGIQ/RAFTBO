"""Study B: Bayesian optimization in the virtual reactor (4 initial experiments + 10 iterations x 2).

One process per (strategy, run seed). Each finished run is saved at once to
results/study_b_runs/<strategy>_s<seed>.csv, so a restart skips finished runs.
All runs are then joined into results/study_b_experiments.csv.

Run (from the benchmark folder):
  python -m study_b.run_study_b                          (30 seeds x 5 strategies; PCINN runs take about 1 h each)
  python -m study_b.run_study_b --seeds 0 --iters 1 --name check     (quick check)
"""
import argparse
import glob
import os
import time
from multiprocessing import Pool

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
COST = {'PCINN': 100, 'NN': 2, 'GP-out': 1, 'GP-obj': 1, 'Random': 0}   # job order only


def job(args):
    name, seed, n_iter, run_dir = args
    import torch
    torch.set_num_threads(1)
    from study_b.bo_loop import run_bo
    t0 = time.time()
    try:
        data = run_bo(name, seed, n_iter=n_iter)
    except Exception:                      # log and go on; the other runs keep going
        import traceback
        return name, seed, -1.0, traceback.format_exc()
    df = pd.DataFrame(data)
    df['run_s'] = time.time() - t0
    out = os.path.join(run_dir, f'{name}_s{seed}.csv')
    df.to_csv(out + '.tmp', index=False)
    os.replace(out + '.tmp', out)
    return name, seed, time.time() - t0, ''


def main():
    from study_b.bo_loop import STRATEGIES, N_ITER
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='*', default=list(range(30)))
    ap.add_argument('--strategies', nargs='*', default=list(STRATEGIES))
    ap.add_argument('--iters', type=int, default=N_ITER)
    ap.add_argument('--procs', type=int, default=14)
    ap.add_argument('--name', default='study_b', help='prefix of the output files')
    a = ap.parse_args()
    run_dir = os.path.join(RES, f'{a.name}_runs')
    os.makedirs(run_dir, exist_ok=True)
    jobs = [(s, seed, a.iters, run_dir) for s in a.strategies for seed in a.seeds
            if not os.path.exists(os.path.join(run_dir, f'{s}_s{seed}.csv'))]
    jobs.sort(key=lambda j: -COST[j[0]])          # longest runs first
    print(f'{len(jobs)} runs to do, {a.procs} processes', flush=True)
    t0 = time.time()
    with Pool(a.procs) as pool:
        for i, (name, seed, dt, err) in enumerate(pool.imap_unordered(job, jobs)):
            if err:
                print(f'{i + 1}/{len(jobs)} {name} seed {seed}: FAILED\n{err}', flush=True)
                continue
            print(f'{i + 1}/{len(jobs)} {name} seed {seed}: {dt / 60:.1f} min '
                  f'(total {(time.time() - t0) / 60:.1f} min)', flush=True)
    files = sorted(glob.glob(os.path.join(run_dir, '*_s*.csv')))
    allx = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    out = os.path.join(RES, f'{a.name}_experiments.csv')
    allx.to_csv(out, index=False)
    print(f'saved {out} ({len(files)} runs)')


if __name__ == '__main__':
    main()
