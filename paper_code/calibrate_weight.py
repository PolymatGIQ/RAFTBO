"""
Sensitivity of the kinetic calibration to the loss weights.

calibrate.py fits omega = kp/sqrt(kt), Ctr = kr/kp, f and fc by minimising
    W_X * L_X + W_MN * L_Mn + W_PDI * L_PDI
(normalised mean-square residuals of conversion, Mn and dispersity). Only the ratios
W_MN/W_X and W_PDI/W_X matter. This script repeats the fit for

  - a 7 x 7 logarithmic grid of the two ratios (W_MN/W_X: 0.1 to 10, W_PDI/W_X: 0.01 to 10),
  - 100 random weightings drawn log-uniformly from the same ranges,
  - the weights used in calibrate.py,

with W_X fixed at 3. All other settings (data, bounds, optimiser, starting values) are
those of calibrate.py. Fits that diverge are reported and left out of the figure.

Usage (from this folder):
    python calibrate_weight_sensitivity.py

Output:
    tables/calibration_weight_sensitivity.csv
    figures/calibration_weight_sensitivity.png
    figures/calibration_weight_sensitivity.pdf

Runtime: about 30 s per fit on one core; the fits run in parallel.
"""

import contextlib
import io
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(HERE, 'data', 'data_gp_campaign.xlsx')
OUT_TABLE = os.path.join(HERE, 'tables', 'calibration_weight_sensitivity.csv')
OUT_FIG = os.path.join(HERE, 'figures', 'calibration_weight_sensitivity')

INPUT_COLS = ['M0', 'R0', 'I0', 'Temp', 'time']
W_X = 3.0                                    # reference weight; only ratios matter
RATIO_MN = (0.1, 10.0)                       # range of W_MN / W_X
RATIO_PDI = (0.01, 10.0)                     # range of W_PDI / W_X
N_GRID, N_RANDOM, SEED = 7, 100, 1

_state = {}


def _setup():
    """Import calibrate.py quietly and load the data (once per process)."""
    if _state:
        return _state
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        cwd = os.getcwd()
        os.chdir(tmp)                        # calibrate.py creates an output folder at import
        sys.path.insert(0, HERE)
        try:
            import calibrate as C
        finally:
            os.chdir(cwd)
    df = pd.read_excel(DATA_FILE)
    inputs = torch.tensor(df[INPUT_COLS].values, dtype=torch.float32).double()
    targets = torch.tensor(df[['X', 'Mn', 'PDI']].values, dtype=torch.float32).double()
    _state.update(
        C=C, inputs=inputs, targets=targets,
        pdi_mask=targets[:, 0] >= C.PDI_VALID_MIN_X,
        scale=torch.tensor([float(targets[:, j].max() - targets[:, j].min()) + 1e-6
                            for j in range(3)], dtype=torch.float64),
        temperature=float(inputs[:, 3].unique()[0]),
    )
    return _state


def fit(weights):
    """Run the calibration of calibrate.py with the given (W_X, W_MN, W_PDI)."""
    s = _setup()
    C = s['C']
    C.W_X, C.W_MN, C.W_PDI = weights         # read by C.compute_loss
    model = C.RAFTCalibrationModel(C._A_OMEGA_INIT, C._EA_OMEGA_INIT, C._A_CTR_INIT,
                                   C._EA_CTR_INIT, optimize_Ea=C.OPTIMIZE_EA)
    opt = torch.optim.Adam(model.parameters(), lr=C.LR)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5,
                                                       patience=500, min_lr=1e-6)
    for _ in range(C.N_ITERS):
        opt.zero_grad()
        loss = C.compute_loss(model(s['inputs']), s['targets'], s['pdi_mask'], s['scale'])[0]
        loss.backward()
        opt.step()
        sched.step(loss.item())
    with torch.no_grad():
        pred = model(s['inputs']).numpy()
        cal = model.get_calibration_factors(s['temperature'])
    t, m = s['targets'].numpy(), s['pdi_mask'].numpy()
    rmse = lambda j, mask=slice(None): float(np.sqrt(np.mean((pred[mask, j] - t[mask, j]) ** 2)))
    return dict(omega=cal['omega'], Ctr=cal['Ctr'], f=cal['f'], fc=cal['fc'],
                rmse_X=rmse(0), rmse_Mn=rmse(1), rmse_PDI=rmse(2, m))


def _job(job):
    kind, r_mn, r_pdi = job
    try:
        res = fit((W_X, W_X * r_mn, W_X * r_pdi))
    except Exception:                        # a diverged fit counts as a failure
        res = {}
    if not np.isfinite(res.get('omega', np.nan)):
        res = dict.fromkeys(['omega', 'Ctr', 'f', 'fc', 'rmse_X', 'rmse_Mn', 'rmse_PDI'], np.nan)
    return dict(kind=kind, W_Mn_over_W_X=r_mn, W_PDI_over_W_X=r_pdi, **res)


def make_jobs():
    C = _setup()['C']                        # original weights of calibrate.py
    r_mn_grid = np.logspace(np.log10(RATIO_MN[0]), np.log10(RATIO_MN[1]), N_GRID)
    r_pdi_grid = np.logspace(np.log10(RATIO_PDI[0]), np.log10(RATIO_PDI[1]), N_GRID)
    jobs = [('grid', a, b) for a in r_mn_grid for b in r_pdi_grid]
    rng = np.random.default_rng(SEED)
    for _ in range(N_RANDOM):
        a = 10 ** rng.uniform(np.log10(RATIO_MN[0]), np.log10(RATIO_MN[1]))
        b = 10 ** rng.uniform(np.log10(RATIO_PDI[0]), np.log10(RATIO_PDI[1]))
        jobs.append(('random', a, b))
    jobs.append(('default', C.W_MN / C.W_X,
                 C.W_PDI / C.W_X))
    return jobs


def plot(df, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    plt.rcParams.update({'font.size': 12, 'axes.grid': True, 'grid.alpha': 0.3})
    ref = df[df.kind == 'default'].iloc[0]
    ok = df[(df.kind != 'default') & df.omega.notna()]
    eq = df[(df.kind == 'grid') & np.isclose(df.W_Mn_over_W_X, 1) & np.isclose(df.W_PDI_over_W_X, 1)]
    eq = eq.iloc[0] if len(eq) and np.isfinite(eq.iloc[0].omega) else None

    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5))

    sc = ax[0].scatter(ok.rmse_Mn, ok.rmse_PDI, c=ok.W_PDI_over_W_X, cmap='coolwarm',
                       norm=LogNorm(), s=34, edgecolor='k', lw=0.3)
    ax[0].plot(ref.rmse_Mn, ref.rmse_PDI, '*', color='gold', mec='k', ms=22,
               label=r'weights in calibrate.py ($w_X, w_{Mn}, w_{\mathrm{Đ}}$ = 3, 4, 0.3)')
    if eq is not None:
        ax[0].plot(eq.rmse_Mn, eq.rmse_PDI, 'D', color='lime', mec='k', ms=10,
                   label='equal weights (1, 1, 1)')
    ax[0].set_xlabel(r'RMSE $M_n$ [g/mol]')
    ax[0].set_ylabel(r'RMSE dispersity Đ')
    ax[0].set_title('(a) Weights move the fit along one trade-off curve')
    ax[0].legend(fontsize=10)
    plt.colorbar(sc, ax=ax[0], label=r'$W_{\mathrm{Đ}}/W_X$')

    lo, hi = ok[ok.W_PDI_over_W_X <= 0.3], ok[ok.W_PDI_over_W_X > 0.3]
    ax[1].scatter(hi.W_PDI_over_W_X, hi.omega, s=30, c='lightgray', edgecolor='gray', lw=0.5,
                  label=r'$W_{\mathrm{Đ}}/W_X > 0.3$')
    ax[1].scatter(lo.W_PDI_over_W_X, lo.omega, s=34, c='tab:red', edgecolor='k', lw=0.3,
                  label=r'$W_{\mathrm{Đ}}/W_X \leq 0.3$')
    ax[1].axhline(ref.omega, color='k', ls='--', lw=1,
                  label=f'weights in calibrate.py ($\\omega$ = {ref.omega:.2f})')
    ax[1].axvline(ref.W_PDI_over_W_X, color='gold', lw=2, alpha=0.8)
    ax[1].set_xscale('log')
    ax[1].set_xlabel(r'$W_{\mathrm{Đ}}/W_X$')
    ax[1].set_ylabel(r'fitted $\omega = k_p/\sqrt{k_t}$ at 90 °C')
    ax[1].set_title(r'(b) Fitted $\omega$ is stable for low Đ weight')
    ax[1].legend(loc='upper left', fontsize=10)

    n_all = int((df.kind != 'default').sum())
    fig.suptitle(f'Sensitivity of the rate-constant calibration to the loss weights '
                 f'({len(ok)} of {n_all} fits converged: 7x7 grid + {N_RANDOM} random weightings)',
                 fontsize=12)
    plt.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for ext, kw in (('png', {'dpi': 300}), ('pdf', {})):
        plt.savefig(f'{path}.{ext}', **kw)
        print(f'Saved: {path}.{ext}')
    plt.close(fig)


def main():
    jobs = make_jobs()
    n_workers = max(1, min(len(jobs), (os.cpu_count() or 2) - 2))
    print(f'{len(jobs)} fits on {n_workers} workers ...')
    with ProcessPoolExecutor(n_workers) as pool:
        rows = list(pool.map(_job, jobs))
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT_TABLE), exist_ok=True)
    df.round(5).to_csv(OUT_TABLE, index=False)
    print(f'Saved: {OUT_TABLE}')
    body = df[df.kind != 'default']
    print(f'{int(body.omega.isna().sum())} of {len(body)} fits diverged (excluded from the figure)')
    plot(df, OUT_FIG)


if __name__ == '__main__':
    main()
