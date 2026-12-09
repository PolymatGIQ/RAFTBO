"""
Refitted kinetic quantities at every iteration of the PCINN-BO campaign.

At the start of each iteration, bo_suggest.py refits omega = kp/sqrt(kt), Ctr = kr/kp,
the initiator efficiency f and the combination fraction fc to the experiments available
at that point. This script repeats that refit for the data available before each
iteration (9, 11, ..., 27 experiments) and writes the result to a table.

Usage (from this folder):
    python calibrate_table.py

Output:
    tables/calibration_per_iteration.csv

Notes:
  - Uses recalibrate_rate_constants() from bo_suggest.py (Adam, 1000 iterations,
    learning rate 0.005, starting values from config.py). The fit is deterministic.
  - Ctr is bounded to [1, 200] (calibrate.py). 'Ctr_at_bound' flags a value at the upper limit.
  - The values are recomputed with this code; they were not logged during the campaign.
"""

import contextlib
import io
import os
import tempfile

import numpy as np
import pandas as pd
import torch

DATA_FILE = './data/data_pcinn_campaign.xlsx'
OUT_FILE = './tables/calibration_per_iteration.csv'
INPUT_COLS = ['M0', 'R0', 'I0', 'Temp', 'time']
N_INITIAL, N_PER_ITER, N_ITER = 9, 2, 10


def main():
    # calibrate.py and bo_suggest.py print at import time; keep the output quiet
    with contextlib.redirect_stdout(io.StringIO()):
        import bo_suggest
        from calibrate import CTR_BOUNDS

    df = pd.read_excel(DATA_FILE)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for it in range(1, N_ITER + 1):
            n = N_INITIAL + N_PER_ITER * (it - 1)
            sub = df.iloc[:n]
            inputs = torch.tensor(sub[INPUT_COLS].values, dtype=torch.float32)
            outputs = torch.full((n, 4), float('nan'), dtype=torch.float32)
            outputs[:, 0] = torch.tensor(sub['X'].values, dtype=torch.float32)
            outputs[:, 1] = torch.tensor(sub['Mn'].values, dtype=torch.float32)
            outputs[:, 2] = torch.tensor(sub['PDI'].values, dtype=torch.float32)
            pt = os.path.join(tmp, f'subset_{n}.pt')
            torch.save({'inputs': inputs, 'outputs': outputs, 'n_experiments': n}, pt)

            with contextlib.redirect_stdout(io.StringIO()):
                r = bo_suggest.recalibrate_rate_constants(pt)
            rows.append({
                'iteration': it,
                'n_data': n,
                'omega': r['omega'],
                'Ctr': r['Ctr'],
                'f': r['f'],
                'fc': r['fc'],
                'calib_kt': r['calib_kt'],
                'calib_kr': r['calib_kr'],
                'loss': r['loss'],
                'Ctr_at_bound': bool(np.isclose(r['Ctr'], CTR_BOUNDS[1], rtol=1e-3)),
            })
            print(f"iteration {it:2d} (n = {n:2d}): omega = {r['omega']:.3f}, Ctr = {r['Ctr']:.1f}, "
                  f"f = {r['f']:.3f}, fc = {r['fc']:.3f}")

    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
    pd.DataFrame(rows).round(4).to_csv(OUT_FILE, index=False)
    print(f'Saved: {OUT_FILE}')


if __name__ == '__main__':
    main()
