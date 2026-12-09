"""
PCINN-Based Bayesian Optimization for RAFT Polymerization

Includes a refit of the rate constants at every iteration.

At each BO iteration, the script:
  1. Reads the current dataset from the Excel file (EXCEL_INPUT)
  2. Recalibrates the RAFT rate constants (ω, Ctr, f, fc) on the available data
  3. Updates the analytical model with the new calibration
  4. Trains the PCINN surrogate (which uses the recalibrated physics in its derivative loss)
  5. Runs the acquisition function (EHVI or TS-HVI) to suggest next experiments

This ensures that the PCINN only uses information available at the time of each
decision - the rate constants are fitted to the same data the surrogate sees.

Date: 2026-04-09
"""

import os
import glob
import time
import io
import contextlib
import torch
import numpy as np
import pandas as pd
from pymoo.indicators.hv import HV

from bo_pcinn import PCINNSurrogate, bo_to_pcinn_inputs
from bo_gp import (
    compute_F, compute_rate, unnormalize_log,
    RAFT0, TEMP, MN_TARGET, D_TARGET,
)
from config import ACTIVE_OUTPUT_NAMES
from raft_pytorch import raft_model_torch

# Reproducibility
np.random.seed(42)
torch.manual_seed(42)

# ============================================================================
# USER-CONFIGURABLE PARAMETERS
# ============================================================================

# Acquisition mode: 'ts_hvi' or 'ehvi'
MODE = 'ts_hvi'

# Data - the script reads Excel directly and caches as .pt
EXCEL_INPUT = './data/data_pcinn_campaign.xlsx'
PT_CACHE = './data/data_pcinn_campaign.pt'

# Search space bounds
# Stage 1 bounds (iterations 1 to 5):
BOUNDS_ROUND1 = {
    'time_min': (0.1, 20.0),
    'R1':       (1.0, 10.0),
    'R2':       (15.0, 25.0),
}
# Stage 2 bounds (expanded, from iteration 6 onward):
BOUNDS_ROUND2 = {
    'time_min': (0.1, 5.0),
    'R1':       (0.5, 10.0),
    'R2':       (15.0, 36.0),
}

# Select which bounds to use (BOUNDS_ROUND1 for iterations 1 to 5, BOUNDS_ROUND2 from iteration 6):
BOUNDS = BOUNDS_ROUND1

# Pre-trained models: if True, load PCINN fold models saved by PCINN.py
USE_PRETRAINED = False
PRETRAINED_DIR = './results/models'

# Calibration settings
SKIP_CALIBRATION = False     # If True, use config.py defaults (no recalibration)
CALIB_ITERS = 1000           # Adam iterations for calibration
CALIB_LR = 0.005             # Learning rate for calibration
CALIB_VERBOSE = False        # Print calibration progress

# Acquisition settings
N_CANDIDATES = 2000
N_MC_SAMPLES = 200
N_SUGGEST = 2

# PCINN training settings (only used when USE_PRETRAINED = False)
PCINN_EPOCHS = 1200
PCINN_VERBOSE = False

# Convergence threshold
CONVERGENCE_THRESHOLD = 0.01  # 1%

# Output
OUTPUT_DIR = './results/bo_suggest'

# ============================================================================
# EXCEL → .pt CONVERSION
# ============================================================================

_INPUT_COLS = ['M0', 'R0', 'I0', 'Temp', 'time']
_OUTPUT_COLS = ['X', 'Mn', 'PDI']


def load_excel_to_pt(excel_path, pt_path):
    """Read Excel, convert to .pt, save."""
    print(f"Reading Excel: {excel_path}")
    df = pd.read_excel(excel_path)

    missing_in = [c for c in _INPUT_COLS if c not in df.columns]
    missing_out = [c for c in _OUTPUT_COLS if c not in df.columns]
    if missing_in or missing_out:
        raise ValueError(
            f"Missing columns in {excel_path}:\n"
            f"  Inputs:  {missing_in if missing_in else 'OK'}\n"
            f"  Outputs: {missing_out if missing_out else 'OK'}\n"
            f"  Found:   {df.columns.tolist()}"
        )

    n_exp = len(df)
    inputs = torch.tensor(df[_INPUT_COLS].values, dtype=torch.float32)
    outputs = torch.full((n_exp, 4), float('nan'), dtype=torch.float32)
    outputs[:, 0] = torch.tensor(df['X'].values, dtype=torch.float32)
    outputs[:, 1] = torch.tensor(df['Mn'].values, dtype=torch.float32)
    outputs[:, 2] = torch.tensor(df['PDI'].values, dtype=torch.float32)

    os.makedirs(os.path.dirname(pt_path), exist_ok=True)
    torch.save({'inputs': inputs, 'outputs': outputs, 'n_experiments': n_exp}, pt_path)
    print(f"  Converted {n_exp} experiments → {pt_path}")
    return pt_path


# ============================================================================
# DATA LOADING
# ============================================================================

def load_bo_data(pt_path):
    """Load .pt and derive BO-space variables."""
    raw = torch.load(pt_path, weights_only=False)
    inputs = raw['inputs'].numpy()
    outputs = raw['outputs'].numpy()

    M0, R0, I0, t_s = inputs[:, 0], inputs[:, 1], inputs[:, 2], inputs[:, 4]
    time_min = t_s / 60.0
    R1 = R0 / I0
    R2 = M0 / R0
    X, Mn, D = outputs[:, 0], outputs[:, 1], outputs[:, 2]
    F = compute_F(Mn, D)
    Rate = compute_rate(X, R2, time_min)

    n_exp = len(X)
    data = {
        'time_min': time_min, 'R1': R1, 'R2': R2,
        'Mn': Mn, 'D': D, 'X': X, 'F': F, 'Rate': Rate,
        'n_experiments': n_exp,
    }

    print(f"  {n_exp} experiments in BO space:")
    print(f"    Time:  {time_min.min():.2f} – {time_min.max():.2f} min")
    print(f"    R1:    {R1.min():.3f} – {R1.max():.3f}")
    print(f"    R2:    {R2.min():.3f} – {R2.max():.3f}")
    print(f"    F:     {F.min():.4f} – {F.max():.4f}")
    print(f"    Rate:  {Rate.min():.4f} – {Rate.max():.4f} mg/min")

    return data


# ============================================================================
# RATE CONSTANT RECALIBRATION
# ============================================================================

def recalibrate_rate_constants(pt_path, n_iters=CALIB_ITERS, lr=CALIB_LR, verbose=CALIB_VERBOSE):
    """
    Recalibrate ω = kp/√kt and Ctr = kr/kp on the current dataset.

    Uses the same approach as calibrate.py:
      - kd fixed (AIBN decomposition, well-characterized)
      - kp fixed (calib_kp = 0.70, solvent effect)
      - Optimize ln(A_ω), ln(A_Ctr), f, fc via Adam + backpropagation
      - Ea values fixed (single temperature)

    After calibration, updates config.py globals so that raft_model_batch
    and the PCINN derivative loss use the new rate constants.

    Returns
    -------
    dict with calibration results (omega, Ctr, calib_kt, calib_kr, f, fc, loss)
    """
    import config
    from calibrate import (
        RAFTCalibrationModel, compute_loss,
        _A_OMEGA_INIT, _EA_OMEGA_INIT, _A_CTR_INIT, _EA_CTR_INIT,
        OMEGA_BOUNDS, CTR_BOUNDS, F_LO, F_HI, FC_LO, FC_HI,
        W_X, W_MN, W_PDI, PDI_VALID_MIN_X,
    )

    # Load data
    raw = torch.load(pt_path, weights_only=False)
    inputs = raw['inputs'].double()
    outputs = raw['outputs'].double()
    n_exp = inputs.shape[0]

    targets = torch.stack([outputs[:, 0], outputs[:, 1], outputs[:, 2]], dim=1)

    # PDI validity mask
    X_exp = outputs[:, 0]
    pdi_mask = X_exp >= PDI_VALID_MIN_X

    # Scale factors for loss normalization
    scale_X = max(targets[:, 0].max().item(), 0.01)
    scale_Mn = max(targets[:, 1].max().item(), 1.0)
    scale_PDI = max(targets[:, 2].max().item() - 1.0, 0.01)
    scale_factors = torch.tensor([scale_X, scale_Mn, scale_PDI], dtype=torch.float64)

    # Initialize calibration model
    model = RAFTCalibrationModel(
        A_omega_init=_A_OMEGA_INIT,
        Ea_omega_init=_EA_OMEGA_INIT,
        A_Ctr_init=_A_CTR_INIT,
        Ea_Ctr_init=_EA_CTR_INIT,
        optimize_Ea=False,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=500, min_lr=1e-6)

    # Training loop
    for i in range(n_iters):
        optimizer.zero_grad()
        predictions = model(inputs)
        loss, lx, lm, lp = compute_loss(predictions, targets, pdi_mask, scale_factors)
        loss.backward()
        optimizer.step()
        scheduler.step(loss.item())

        if verbose and ((i + 1) % 1000 == 0 or i == 0):
            with torch.no_grad():
                T_report = inputs[0, 3].item()
                rc = model.compute_rate_constants(torch.tensor(T_report, dtype=torch.float64))
                omega_val = rc['kp'].item() / np.sqrt(rc['kt'].item())
                ctr_val = rc['kr'].item() / rc['kp'].item()
            print(f"    Calib iter {i+1}/{n_iters}: loss={loss.item():.6f}, "
                  f"ω={omega_val:.4f}, Ctr={ctr_val:.4f}")

    # Extract final calibration
    T_main = inputs[0, 3].item()  # Main temperature from data
    cal = model.get_calibration_factors(T_main)
    f_val, fc_val = model.get_f_fc()

    with torch.no_grad():
        pred_final = model(inputs)
        loss_final, _, _, _ = compute_loss(pred_final, targets, pdi_mask, scale_factors)

    result = {
        'omega': cal['omega'],
        'Ctr': cal['Ctr'],
        'calib_kt': cal['calib_kt'],
        'calib_kr': cal['calib_kr'],
        'f': f_val.item(),
        'fc': fc_val.item(),
        'loss': loss_final.item(),
        'T_celsius': T_main,
        'n_data': n_exp,
    }

    # Update config.py globals so that raft_model_batch uses the new values
    config.AP_KT = config.A_KT * cal['calib_kt']
    config.calib_kt = cal['calib_kt']
    config.AP_KR = config.A_KR * cal['calib_kr']
    config.calib_kr = cal['calib_kr']
    config.F_INITIATOR = f_val.item()
    config.F_COUPLING = fc_val.item()

    # Also need to reload the raft_pytorch module's reference to these values.
    # Since raft_pytorch imports F_INITIATOR and F_COUPLING at module level,
    # we need to update them there too.
    import raft_pytorch
    raft_pytorch.F_INITIATOR = f_val.item()
    raft_pytorch.F_COUPLING = fc_val.item()

    return result


# ============================================================================
# SURROGATE LOADING / TRAINING
# ============================================================================

def load_pretrained_surrogate(models_dir, n_expected=None):
    """Load pre-trained PCINN fold models."""
    from PCINN import RAFTNet

    pattern = os.path.join(models_dir, 'pcinn_fold_*.pt')
    model_files = sorted(glob.glob(pattern))

    if not model_files:
        raise FileNotFoundError(
            f"No PCINN models found in {models_dir}.\n"
            f"Run PCINN.py first, or set USE_PRETRAINED = False."
        )

    surrogate = PCINNSurrogate()
    surrogate.ensemble = []

    for path in model_files:
        checkpoint = torch.load(path, weights_only=False)
        model = RAFTNet(
            hidden_layers=checkpoint['hidden_layers'],
            n_outputs=checkpoint['n_outputs'],
            activation=checkpoint['activation'],
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        surrogate.ensemble.append({
            'model': model,
            'norm_params': checkpoint['norm_params'],
        })

    n_loaded = len(surrogate.ensemble)
    print(f"  Loaded {n_loaded} pre-trained PCINN models from {models_dir}")

    if n_expected is not None and n_loaded != n_expected:
        print(f"  WARNING: Expected {n_expected} models (one per data row for LOO), "
              f"but found {n_loaded}.")
        print(f"  The pre-trained models may not match the current dataset.")
        print(f"  Consider setting USE_PRETRAINED = False to retrain.")

    return surrogate


def train_surrogate(data, pcinn_epochs, pcinn_verbose):
    """Train a PCINN surrogate from scratch using LOO-CV."""
    n_exp = data['n_experiments']
    print(f"  Training from scratch (LOO, {n_exp} folds, {pcinn_epochs} epochs/fold)...")

    surrogate = PCINNSurrogate(n_epochs=pcinn_epochs, verbose=pcinn_verbose)
    surrogate.fit_loo(
        data['time_min'], data['R1'], data['R2'],
        data['Mn'], data['D'], data['X'],
    )

    print(f"  Trained {len(surrogate.ensemble)} fold models")
    return surrogate


# ============================================================================
# CANDIDATE GENERATION
# ============================================================================

def generate_candidates(n_candidates, bounds, seed=None):
    rng = np.random.RandomState(seed)
    cand_norm = rng.rand(n_candidates, 3)
    time_min = unnormalize_log(cand_norm[:, 0], *bounds['time_min'])
    R1       = unnormalize_log(cand_norm[:, 1], *bounds['R1'])
    R2       = unnormalize_log(cand_norm[:, 2], *bounds['R2'])
    return time_min, R1, R2


# ============================================================================
# FAST 2D HYPERVOLUME UTILITIES
# ============================================================================

def compute_hypervolume(Y, ref_point):
    if len(Y) == 0:
        return 0.0
    return HV(ref_point=ref_point)(Y)


def pareto_filter(Y):
    N = len(Y)
    is_nd = np.ones(N, dtype=bool)
    for i in range(N):
        if not is_nd[i]:
            continue
        for j in range(N):
            if i == j or not is_nd[j]:
                continue
            if np.all(Y[j] <= Y[i]) and np.any(Y[j] < Y[i]):
                is_nd[i] = False
                break
    return is_nd


def hvi_2d_vectorized(pf_sorted, ref_point, new_points):
    """
    Fast 2D hypervolume improvement for many candidates at once.
    pf_sorted: Pareto front sorted by obj1 ascending, both objectives minimized.
    """
    C = len(new_points)
    K = len(pf_sorted)
    f_new = new_points[:, 0]
    r_new = new_points[:, 1]
    hvi = np.zeros(C)

    if K == 0:
        hvi = np.maximum(ref_point[0] - f_new, 0.0) * \
              np.maximum(ref_point[1] - r_new, 0.0)
        return hvi

    pf_f = pf_sorted[:, 0]
    pf_r = pf_sorted[:, 1]

    insert_idx = np.searchsorted(pf_f, f_new, side='right')
    ceiling = np.where(insert_idx == 0, ref_point[1], pf_r[insert_idx - 1])
    dominated = (r_new >= ceiling) | (f_new >= ref_point[0]) | (r_new >= ref_point[1])

    for ci in np.where(~dominated)[0]:
        fn, rn = f_new[ci], r_new[ci]
        idx = insert_idx[ci]
        right = pf_f[idx] if idx < K else ref_point[0]
        gain = (right - fn) * (ceiling[ci] - rn)
        j = idx
        while j < K and pf_r[j] > rn:
            next_f = pf_f[j + 1] if j + 1 < K else ref_point[0]
            gain += (next_f - pf_f[j]) * (pf_r[j] - rn)
            j += 1
        hvi[ci] = gain

    return hvi


def greedy_hv_pick(base_Y, cand_Y, ref_point, k):
    picked = []
    hv_gains = []
    nd_mask = pareto_filter(base_Y)
    current_pf = base_Y[nd_mask].copy()

    for _ in range(min(k, len(cand_Y))):
        order = np.argsort(current_pf[:, 0])
        pf_sorted = current_pf[order]
        hvi = hvi_2d_vectorized(pf_sorted, ref_point, cand_Y)
        for idx in picked:
            hvi[idx] = -1.0
        best_idx = np.argmax(hvi)
        best_gain = hvi[best_idx]
        if best_gain <= 0:
            break
        picked.append(best_idx)
        hv_gains.append(best_gain)
        current_pf = np.vstack([current_pf, cand_Y[best_idx:best_idx+1]])
        nd = pareto_filter(current_pf)
        current_pf = current_pf[nd]

    return picked, hv_gains


# ============================================================================
# PER-MODEL PREDICTION
# ============================================================================

def predict_per_model(surrogate, time_min, R1, R2):
    from PCINN import normalize, denormalize
    inputs = bo_to_pcinn_inputs(time_min, R1, R2)
    time_min = np.asarray(time_min, dtype=float)
    R2 = np.asarray(R2, dtype=float)
    name_to_idx = {name: i for i, name in enumerate(ACTIVE_OUTPUT_NAMES)}

    per_model_preds = []
    for entry in surrogate.ensemble:
        model = entry['model']
        p = entry['norm_params']
        with torch.no_grad():
            in_norm = normalize(inputs, p['input_min'], p['input_max'])
            out_norm = model(in_norm)
            pred_active = denormalize(out_norm, p['output_min'], p['output_max'])
        pred_np = pred_active.numpy()

        # Replace NaN with 0 to prevent propagation (can happen if
        # normalization range is zero for a fold, e.g. output_min == output_max)
        pred_np = np.nan_to_num(pred_np, nan=0.0)

        pred_X  = np.clip(pred_np[:, name_to_idx['X']], 0.0, 1.0)
        pred_Mn = np.maximum(pred_np[:, name_to_idx['Mn']], 0.0)
        pred_D  = np.maximum(pred_np[:, name_to_idx['PDI']], 1.0)
        per_model_preds.append({
            'Mn': pred_Mn, 'D': pred_D, 'X': pred_X,
            'F': compute_F(pred_Mn, pred_D),
            'Rate': compute_rate(pred_X, R2, time_min),
        })
    return per_model_preds


# ============================================================================
# ACQUISITION: TS-HVI
# ============================================================================

def acquire_ts_hvi(surrogate, data, cand_time, cand_R1, cand_R2,
                   ref_point, n_suggest):
    n_models = len(surrogate.ensemble)
    print(f"  TS-HVI: {n_models} posterior samples (LOO fold models)")
    per_model = predict_per_model(surrogate, cand_time, cand_R1, cand_R2)

    pareto_candidates = []
    for s, preds in enumerate(per_model):
        Y_s = np.column_stack([preds['F'], -preds['Rate']])
        nd_mask = pareto_filter(Y_s)
        for idx in np.where(nd_mask)[0]:
            pareto_candidates.append((idx, Y_s[idx, 0], Y_s[idx, 1]))

    if not pareto_candidates:
        print("  WARNING: No Pareto candidates found. Falling back to random.")
        return list(np.random.choice(len(cand_time), size=n_suggest, replace=False)), [0.0]*n_suggest

    seen = {}
    for idx, f, neg_r in pareto_candidates:
        if idx not in seen:
            seen[idx] = [(f, neg_r)]
        else:
            seen[idx].append((f, neg_r))

    unique_indices = list(seen.keys())
    unique_Y = np.array([
        [np.mean([v[0] for v in seen[idx]]), np.mean([v[1] for v in seen[idx]])]
        for idx in unique_indices
    ])

    print(f"  Pooled {len(unique_indices)} unique Pareto candidates "
          f"from {len(pareto_candidates)} total nominations")

    obs_Y = np.column_stack([data['F'], -data['Rate']])
    picked_pool_idx, hv_gains = greedy_hv_pick(obs_Y, unique_Y, ref_point, n_suggest)

    if len(picked_pool_idx) == 0:
        print("  WARNING: No HV improvement found. Selecting highest-Rate candidates.")
        # Fallback: pick candidates with highest predicted Rate
        rate_means = np.array([np.mean([v[1] for v in seen[idx]]) for idx in unique_indices])
        best_rate_idx = np.argsort(rate_means)[:n_suggest]  # most negative = highest Rate
        selected = [unique_indices[i] for i in best_rate_idx]
        hv_gains = [0.0] * len(selected)
        return selected, hv_gains

    for i, (pi, gain) in enumerate(zip(picked_pool_idx, hv_gains)):
        print(f"    Batch {i+1}: selected candidate {unique_indices[pi]}, "
              f"HV gain = {gain:.6f}")

    selected = [unique_indices[i] for i in picked_pool_idx]
    return selected, hv_gains


# ============================================================================
# ACQUISITION: EHVI (fast, vectorized)
# ============================================================================

def acquire_ehvi(surrogate, data, cand_time, cand_R1, cand_R2,
                 ref_point, n_suggest, n_mc_samples=N_MC_SAMPLES):
    print(f"  EHVI: {n_mc_samples} MC samples, sequential greedy batch")
    per_model = predict_per_model(surrogate, cand_time, cand_R1, cand_R2)
    n_cand = len(cand_time)

    F_samples = np.array([p['F'] for p in per_model])
    Rate_samples = np.array([p['Rate'] for p in per_model])
    F_mean = F_samples.mean(axis=0)
    F_std  = np.maximum(F_samples.std(axis=0), 1e-8)
    Rate_mean = Rate_samples.mean(axis=0)
    Rate_std  = np.maximum(Rate_samples.std(axis=0), 1e-8)

    obs_Y = np.column_stack([data['F'], -data['Rate']])
    nd_mask = pareto_filter(obs_Y)
    obs_nd = obs_Y[nd_mask]

    selected = []
    ehvi_values = []
    current_pf = obs_nd.copy()
    rng = np.random.RandomState(42)

    for batch_idx in range(n_suggest):
        order = np.argsort(current_pf[:, 0])
        pf_sorted = current_pf[order]

        F_draws = rng.normal(F_mean, F_std, size=(n_mc_samples, n_cand))
        Rate_draws = rng.normal(Rate_mean, Rate_std, size=(n_mc_samples, n_cand))
        F_draws = np.maximum(F_draws, 0.0)
        Rate_draws = np.maximum(Rate_draws, 0.0)

        ehvi = np.zeros(n_cand)
        for s in range(n_mc_samples):
            new_points = np.column_stack([F_draws[s], -Rate_draws[s]])
            hvi_s = hvi_2d_vectorized(pf_sorted, ref_point, new_points)
            ehvi += hvi_s
        ehvi /= n_mc_samples

        for idx in selected:
            ehvi[idx] = -1.0

        best_idx = np.argmax(ehvi)
        selected.append(best_idx)
        ehvi_values.append(ehvi[best_idx])

        print(f"    Batch {batch_idx + 1}: selected candidate {best_idx}, "
              f"EHVI = {ehvi[best_idx]:.6f}")

        new_F = F_mean[best_idx]
        new_neg_Rate = -Rate_mean[best_idx]
        current_pf = np.vstack([current_pf, [[new_F, new_neg_Rate]]])
        nd = pareto_filter(current_pf)
        current_pf = current_pf[nd]

    return selected, ehvi_values


# ============================================================================
# CONVERGENCE SUMMARY
# ============================================================================

def print_convergence_summary(data, ref_point, hv_gains_or_ehvi, mode):
    obs_Y = np.column_stack([data['F'], -data['Rate']])
    nd_mask = pareto_filter(obs_Y)
    obs_nd = obs_Y[nd_mask]

    current_hv = compute_hypervolume(obs_nd, ref_point)
    total_gain = sum(hv_gains_or_ehvi)
    relative_gain = total_gain / current_hv * 100.0 if current_hv > 0 else float('inf')

    print("\n" + "=" * 70)
    print("CONVERGENCE SUMMARY")
    print("=" * 70)

    best_F_idx = np.argmin(data['F'])
    best_Rate_idx = np.argmax(data['Rate'])

    print(f"\n  Best F achieved:    {data['F'][best_F_idx]:.4f} "
          f"(experiment #{best_F_idx + 1}: "
          f"t={data['time_min'][best_F_idx]:.2f} min, "
          f"R1={data['R1'][best_F_idx]:.3f}, "
          f"R2={data['R2'][best_F_idx]:.3f})")
    print(f"  Best Rate achieved: {data['Rate'][best_Rate_idx]:.4f} mg/min "
          f"(experiment #{best_Rate_idx + 1}: "
          f"t={data['time_min'][best_Rate_idx]:.2f} min, "
          f"R1={data['R1'][best_Rate_idx]:.3f}, "
          f"R2={data['R2'][best_Rate_idx]:.3f})")

    n_pareto = nd_mask.sum()
    print(f"\n  Current Pareto front: {n_pareto} non-dominated experiments")

    pf_header = f"    {'#':<6} {'time(min)':>10} {'R1':>8} {'R2':>8} {'F':>8} {'Rate':>10}"
    print(pf_header)
    print("    " + "─" * (len(pf_header) - 4))

    pf_indices = np.where(nd_mask)[0]
    sort_order = np.argsort(data['F'][pf_indices])
    for rank, idx in enumerate(pf_indices[sort_order]):
        print(f"    {idx+1:<6} {data['time_min'][idx]:>10.3f} "
              f"{data['R1'][idx]:>8.3f} {data['R2'][idx]:>8.3f} "
              f"{data['F'][idx]:>8.4f} {data['Rate'][idx]:>10.4f}")

    print(f"\n  Current hypervolume:     {current_hv:.4f}")
    gain_label = "HV gain" if mode == 'ts_hvi' else "Expected HV gain"
    print(f"  {gain_label} (total): {total_gain:.6f}")
    print(f"  Relative improvement:    {relative_gain:.2f}%")

    if relative_gain < CONVERGENCE_THRESHOLD * 100:
        print(f"\n  ** CONVERGENCE SIGNAL: Relative HV improvement ({relative_gain:.2f}%) "
              f"is below {CONVERGENCE_THRESHOLD*100:.1f}% threshold.")
        print(f"     The Pareto front may be near-optimal within the current search bounds.")
        print(f"     Consider: (a) stopping, (b) expanding the search bounds, or "
              f"(c) increasing N_CANDIDATES for finer exploration.")
    else:
        print(f"\n  Optimization is still improving. Continue the BO loop.")


# ============================================================================
# MAIN SUGGESTION PIPELINE
# ============================================================================

def run_suggestions(mode=MODE, excel_input=EXCEL_INPUT, pt_cache=PT_CACHE,
                    bounds=BOUNDS, use_pretrained=USE_PRETRAINED,
                    pretrained_dir=PRETRAINED_DIR,
                    skip_calibration=SKIP_CALIBRATION,
                    calib_iters=CALIB_ITERS, calib_lr=CALIB_LR,
                    calib_verbose=CALIB_VERBOSE,
                    n_candidates=N_CANDIDATES, n_suggest=N_SUGGEST,
                    n_mc_samples=N_MC_SAMPLES, pcinn_epochs=PCINN_EPOCHS,
                    pcinn_verbose=PCINN_VERBOSE):
    """
    Full pipeline: Excel → .pt → calibrate → train/load PCINN → acquire → suggest.
    """
    print("=" * 70)
    print("PCINN-BASED BAYESIAN OPTIMIZATION")
    print(f"Acquisition mode: {mode.upper()}")
    print(f"Surrogate:        {'pre-trained' if use_pretrained else 'train from scratch'}")
    print(f"Calibration:      {'SKIP (using config defaults)' if skip_calibration else 'recalibrate on current data'}")
    print(f"Search bounds:    time [{bounds['time_min'][0]}, {bounds['time_min'][1]}], "
          f"R1 [{bounds['R1'][0]}, {bounds['R1'][1]}], R2 [{bounds['R2'][0]}, {bounds['R2'][1]}]")
    print("=" * 70)

    # 1. Convert Excel → .pt
    print(f"\nStep 1: Loading data")
    load_excel_to_pt(excel_input, pt_cache)
    data = load_bo_data(pt_cache)

    # Build dynamic output filename based on number of training points
    n_pts = data['n_experiments']
    output_excel = os.path.join(OUTPUT_DIR, f'suggestions_n{n_pts}.xlsx')

    # 2. Recalibrate rate constants
    print(f"\nStep 2: Rate constant calibration")
    if skip_calibration:
        import config
        print(f"  Skipped. Using config.py defaults:")
        print(f"    calib_kp = {config.calib_kp}, calib_kt = {config.calib_kt}, "
              f"calib_kr = {config.calib_kr}")
        print(f"    f = {config.F_INITIATOR}, fc = {config.F_COUPLING}")
    else:
        print(f"  Calibrating on {data['n_experiments']} experiments "
              f"({calib_iters} iterations)...")
        t0 = time.time()

        if calib_verbose:
            cal_result = recalibrate_rate_constants(
                pt_cache, n_iters=calib_iters, lr=calib_lr, verbose=True)
        else:
            # Suppress calibrate.py print statements at import time
            with contextlib.redirect_stdout(io.StringIO()):
                cal_result = recalibrate_rate_constants(
                    pt_cache, n_iters=calib_iters, lr=calib_lr, verbose=False)

        elapsed = time.time() - t0
        print(f"  Calibration complete in {elapsed:.1f}s")
        print(f"    ω = kp/√kt = {cal_result['omega']:.4f}")
        print(f"    Ctr = kr/kp = {cal_result['Ctr']:.4f}")
        print(f"    calib_kt   = {cal_result['calib_kt']:.2f}")
        print(f"    calib_kr   = {cal_result['calib_kr']:.2f}")
        print(f"    f          = {cal_result['f']:.4f}")
        print(f"    fc         = {cal_result['fc']:.4f}")
        print(f"    Final loss = {cal_result['loss']:.6f}")

    # 3. Get PCINN surrogate
    print(f"\nStep 3: PCINN surrogate")
    t0 = time.time()

    if use_pretrained:
        surrogate = load_pretrained_surrogate(
            pretrained_dir, n_expected=data['n_experiments'])
    else:
        surrogate = train_surrogate(data, pcinn_epochs, pcinn_verbose)

    elapsed = time.time() - t0
    print(f"  Ready in {elapsed:.1f}s ({len(surrogate.ensemble)} ensemble members)")

    # 4. Generate candidates
    print(f"\nStep 4: Generating {n_candidates} random candidates")
    cand_time, cand_R1, cand_R2 = generate_candidates(
        n_candidates, bounds, seed=123)

    # 5. Reference point
    obs_F = data['F']
    obs_neg_Rate = -data['Rate']
    ref_F = max(obs_F) * 1.1
    ref_neg_Rate = max(obs_neg_Rate) * 1.1
    ref_point = np.array([ref_F, ref_neg_Rate])
    print(f"  Reference point: F={ref_F:.4f}, -Rate={ref_neg_Rate:.4f}")

    # 6. Run acquisition
    print(f"\nStep 5: {mode.upper()} acquisition (selecting {n_suggest} experiments)")
    t0 = time.time()

    if mode == 'ts_hvi':
        selected_idx, hv_gains = acquire_ts_hvi(
            surrogate, data, cand_time, cand_R1, cand_R2,
            ref_point, n_suggest)
    elif mode == 'ehvi':
        selected_idx, hv_gains = acquire_ehvi(
            surrogate, data, cand_time, cand_R1, cand_R2,
            ref_point, n_suggest, n_mc_samples=n_mc_samples)
    else:
        raise ValueError(f"Unknown mode: '{mode}'. Use 'ts_hvi' or 'ehvi'.")

    elapsed = time.time() - t0
    print(f"  Acquisition complete in {elapsed:.1f}s")

    # 7. Ensemble predictions at selected points
    sel_time = cand_time[selected_idx]
    sel_R1   = cand_R1[selected_idx]
    sel_R2   = cand_R2[selected_idx]

    # Use predict_per_model for robust ensemble prediction
    # (avoids NaN issues from normalization edge cases in surr.predict)
    per_model_sel = predict_per_model(surrogate, sel_time, sel_R1, sel_R2)
    n_sel = len(selected_idx)

    # Compute ensemble mean and std from per-model predictions
    Mn_stack = np.array([p['Mn'] for p in per_model_sel])
    D_stack  = np.array([p['D'] for p in per_model_sel])
    X_stack  = np.array([p['X'] for p in per_model_sel])
    F_stack  = np.array([p['F'] for p in per_model_sel])
    Rate_stack = np.array([p['Rate'] for p in per_model_sel])

    preds = {
        'Mn': Mn_stack.mean(axis=0), 'D': D_stack.mean(axis=0),
        'X': X_stack.mean(axis=0), 'F': F_stack.mean(axis=0),
        'Rate': Rate_stack.mean(axis=0),
        'Mn_std': Mn_stack.std(axis=0), 'D_std': D_stack.std(axis=0),
        'X_std': X_stack.std(axis=0),
    }

    # 8. Print suggested experiments
    print("\n" + "=" * 70)
    print("SUGGESTED NEXT EXPERIMENTS")
    print("=" * 70)

    header = (f"{'#':<4} {'time(min)':>10} {'R1':>8} {'R2':>8} │ "
              f"{'Mn':>8} {'D':>6} {'X':>6} {'F':>8} {'Rate':>8}")
    print(header)
    print("─" * len(header))

    for i in range(len(selected_idx)):
        line = (f"{i+1:<4} {sel_time[i]:>10.3f} {sel_R1[i]:>8.3f} {sel_R2[i]:>8.3f} │ "
                f"{preds['Mn'][i]:>8.1f} {preds['D'][i]:>6.3f} {preds['X'][i]:>6.3f} "
                f"{preds['F'][i]:>8.4f} {preds['Rate'][i]:>8.4f}")
        print(line)

    # Prediction uncertainty
    print("\nPrediction uncertainty (ensemble std):")
    header2 = f"{'#':<4} {'Mn_std':>10} {'D_std':>10} {'X_std':>10}"
    print(header2)
    print("─" * len(header2))
    for i in range(len(selected_idx)):
        print(f"{i+1:<4} {preds['Mn_std'][i]:>10.2f} {preds['D_std'][i]:>10.4f} "
              f"{preds['X_std'][i]:>10.4f}")

    # Physical concentrations
    print("\nCorresponding concentrations (for experiment setup):")
    header3 = (f"{'#':<4} {'[M]0':>10} {'[RAFT]0':>10} {'[I]0':>10} "
               f"{'T(°C)':>8} {'t(s)':>8}")
    print(header3)
    print("─" * len(header3))
    for i in range(len(selected_idx)):
        M0 = sel_R2[i] * RAFT0
        I0 = RAFT0 / sel_R1[i]
        t_s = sel_time[i] * 60.0
        print(f"{i+1:<4} {M0:>10.4f} {RAFT0:>10.4f} {I0:>10.4f} "
              f"{TEMP:>8.1f} {t_s:>8.1f}")

    # 9. Convergence summary
    print_convergence_summary(data, ref_point, hv_gains, mode)

    # 10. Save to Excel
    os.makedirs(os.path.dirname(output_excel), exist_ok=True)

    df = pd.DataFrame({
        'R1_RAFT_to_I': sel_R1,
        'R2_M_to_RAFT': sel_R2,
        'time_min': sel_time,
        'M0': sel_R2 * RAFT0,
        'R0': RAFT0,
        'I0': RAFT0 / sel_R1,
        'T_C': TEMP,
        't_s': sel_time * 60.0,
        'Mn_pred': preds['Mn'],
        'D_pred': preds['D'],
        'X_pred': preds['X'],
        'F_pred': preds['F'],
        'Rate_pred': preds['Rate'],
        'Mn_std': preds['Mn_std'],
        'D_std': preds['D_std'],
        'X_std': preds['X_std'],
    })
    df.to_excel(output_excel, index=False)
    print(f"\nSuggestions saved to: {output_excel}")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)

    return df


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    run_suggestions(
        mode=MODE,
        excel_input=EXCEL_INPUT,
        pt_cache=PT_CACHE,
        bounds=BOUNDS,
        use_pretrained=USE_PRETRAINED,
        pretrained_dir=PRETRAINED_DIR,
        skip_calibration=SKIP_CALIBRATION,
        calib_iters=CALIB_ITERS,
        calib_lr=CALIB_LR,
        calib_verbose=CALIB_VERBOSE,
        n_candidates=N_CANDIDATES,
        n_suggest=N_SUGGEST,
        n_mc_samples=N_MC_SAMPLES,
        pcinn_epochs=PCINN_EPOCHS,
        pcinn_verbose=PCINN_VERBOSE,
    )
