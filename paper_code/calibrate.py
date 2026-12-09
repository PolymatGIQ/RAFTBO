"""
Rate Constant Calibration via Backpropagation

Optimizes the RAFT kinetic model rate constants to fit experimental data
using PyTorch autograd and the Adam optimizer.

Instead of calibrating kp, kt, kr independently, we reparameterize in
terms of physically meaningful ratios:

  Ratio 1:  ω = kp / sqrt(kt) - controls polymerization rate (conversion X)
  Ratio 2:  Ctr = kr / kp    - controls dispersity (PDI)

Each ratio follows its own Arrhenius form:

  kp/sqrt(kt) = A_ratio * exp(-Ea_ratio / (R*T))
  Ctr         = A_Ctr   * exp(-Ea_Ctr   / (R*T))

Since kp is fixed (calib_kp = 0.70, solvent effect),
optimizing these ratios uniquely determines kt(T) and kr(T).

Optimizable parameters (as nn.Parameter):
  - ln(A_ratio), Ea_ratio   →  temperature-dependent kp/sqrt(kt)
  - ln(A_Ctr),   Ea_Ctr     →  temperature-dependent Ctr

When data is at a single temperature (e.g., all 90°C), only the value of
each ratio at that temperature is identifiable, not A and Ea separately.
In this case, Ea values are frozen at literature defaults and only ln(A)
is optimized. When multi-temperature data is available, both A and Ea
can be released.

Usage:
    python calibrate.py

Date: 2026-03-05
"""

import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from raft_pytorch import raft_model_torch
from config import (
    R_GAS, MW_MONOMER, MW_RAFT, F_INITIATOR, F_COUPLING,
    A_KP, EA_KP, A_KT, EA_KT, A_KR, EA_KR, AP_KD, EA_KD,
    PDI_VALID_MIN_X,
)

# ============================================================================
# USER SETTINGS
# ============================================================================

DATA_FILE = './data/data_gp_campaign.pt'

# Optimization
N_ITERS = 5000              # Adam iterations
LR = 0.005                  # Learning rate
PRINT_EVERY = 500           # Print progress every N iterations

# Loss weights for each output (relative importance)
# Adjust if one output dominates the loss
W_X = 3.0                   # Conversion
W_MN = 4.0                  # Molecular weight (will be normalized by scale)
W_PDI = 0.3                 # Dispersity (lower weight: PDI equation is approximate)


# Physical bounds for the optimizable ratios
# These prevent the optimizer from reaching physically unrealistic values.
# ω = kp/√kt: for acrylates in solution, ω is typically 0.1–10 L^0.5/(mol^0.5·s^0.5)
#   Lower: very slow propagation or very fast termination
#   Upper: bulk-like propagation with diffusion-suppressed termination
OMEGA_BOUNDS = (0.1, 15.0)
# Ctr = kr/kp: for trithiocarbonates with activated monomers, Ctr is typically 1–200
#   Lower: poor RAFT control (slow transfer)
#   Upper: very fast transfer (best dithiobenzoates reach ~100-200)
CTR_BOUNDS = (1.0, 200.0)

# f (initiator efficiency): AIBN with acrylates in dilute solution
#   Literature range 0.3–0.7 [Buback et al., J. Polym. Sci. A, 2004; Moad et al., Pure Appl. Chem. 97, 2025]
F_LO, F_HI = 0.3, 0.7
# fc (coupling fraction): fraction of termination by combination
#   Acrylates: 0.0 (pure disproportionation) to 0.8 (significant combination)
#   [Buback et al., Macromol. Chem. Phys. 2010; chain-length dependent in reality]
FC_LO, FC_HI = 0.0, 0.8


# Whether to optimize Ea values (requires multi-temperature data)
# Set to False when all data is at a single temperature
OPTIMIZE_EA = False

# Output directory
os.makedirs('results/calibration', exist_ok=True)


# ============================================================================
# FIXED PARAMETERS (not optimized)
# ============================================================================

# kp: fixed (solvent effect, see config.py)
CALIB_KP = 0.70
AP_KP = A_KP * CALIB_KP              # Calibrated kp pre-exponential

# kd: AIBN decomposition - well-characterized, not optimized
# (AP_KD and EA_KD imported from config.py)


# ============================================================================
# INITIAL GUESSES FOR OPTIMIZABLE PARAMETERS
# ============================================================================
# We work in log-space for pre-exponentials to ensure positivity and
# improve optimizer conditioning.
#
# Ratio 1: kp / sqrt(kt)
#   kp = Ap * exp(-Ea_p / RT)
#   kt = At * exp(-Ea_t / RT)
#   kp/sqrt(kt) = (Ap / sqrt(At)) * exp(-(Ea_p - 0.5*Ea_t) / RT)
#               = A_ratio * exp(-Ea_ratio / RT)
#   where A_ratio = Ap / sqrt(At),  Ea_ratio = Ea_p - 0.5 * Ea_t
#
# Ratio 2: Ctr = kr / kp
#   kr = Ar * exp(-Ea_r / RT)
#   Ctr = (Ar / Ap) * exp(-(Ea_r - Ea_p) / RT)
#       = A_Ctr * exp(-Ea_Ctr / RT)
#   where A_Ctr = Ar / Ap,  Ea_Ctr = Ea_r - Ea_p

# Current calibrated values for initial guesses
_AP_KT_CURRENT = A_KT * 30.0     # current calib_kt = 30
_AP_KR_CURRENT = A_KR * 80.0     # current calib_kr = 80

# Initial A_omega = Ap_kp / sqrt(Ap_kt)
_A_OMEGA_INIT = AP_KP / np.sqrt(_AP_KT_CURRENT)
_EA_OMEGA_INIT = EA_KP - 0.5 * EA_KT      # = 16800 - 5000 = 11800 J/mol

# Initial A_Ctr = Ap_kr / Ap_kp
_A_CTR_INIT = _AP_KR_CURRENT / AP_KP
_EA_CTR_INIT = EA_KR - EA_KP              # = 15400 - 16800 = -1400 J/mol

print(f"Initial guesses:")
print(f"  A_omega  = {_A_OMEGA_INIT:.4e}   (ω = kp/√kt pre-exponential)")
print(f"  Ea_omega = {_EA_OMEGA_INIT:.1f} J/mol")
print(f"  A_Ctr    = {_A_CTR_INIT:.4e}   (Ctr = kr/kp pre-exponential)")
print(f"  Ea_Ctr   = {_EA_CTR_INIT:.1f} J/mol")
print(f"\nPhysical bounds:")
print(f"  ω   ∈ [{OMEGA_BOUNDS[0]}, {OMEGA_BOUNDS[1]}]")
print(f"  Ctr ∈ [{CTR_BOUNDS[0]}, {CTR_BOUNDS[1]}]")
print(f"  f   ∈ [{F_LO}, {F_HI}]   (initial: {F_INITIATOR})")
print(f"  fc  ∈ [{FC_LO}, {FC_HI}]   (initial: {F_COUPLING})")

# Verify at 90°C
_T_CHECK = 90.0 + 273.15
_omega_check = _A_OMEGA_INIT * np.exp(-_EA_OMEGA_INIT / (R_GAS * _T_CHECK))
_ctr_check = _A_CTR_INIT * np.exp(-_EA_CTR_INIT / (R_GAS * _T_CHECK))
print(f"\n  At 90°C:")
print(f"    ω = kp/√kt = {_omega_check:.4f}")
print(f"    Ctr = kr/kp = {_ctr_check:.4f}")


# ============================================================================
# DIFFERENTIABLE RAFT MODEL WITH LEARNABLE PARAMETERS
# ============================================================================

class RAFTCalibrationModel(nn.Module):
    """
    Differentiable RAFT kinetic model with learnable rate constant ratios.

    Optimizable parameters (as nn.Parameter):
        ln_A_omega  : log of pre-exponential for ω = kp/sqrt(kt)
        Ea_omega    : activation energy for ω [J/mol] (optional, requires multi-T data)
        ln_A_Ctr    : log of pre-exponential for Ctr = kr/kp
        Ea_Ctr      : activation energy for Ctr [J/mol] (optional, requires multi-T data)
        raw_f       : unconstrained parameter for initiator efficiency f ∈ [F_LO, F_HI]
        raw_fc      : unconstrained parameter for coupling fraction fc ∈ [FC_LO, FC_HI]

    Fixed parameters:
        kp (Ap, Ea_p) : propagation - fixed with calib_kp = 0.70
        kd (Ap, Ea_d) : AIBN decomposition - well-characterized
        MW_M, MW_RAFT : physical constants

    The model computes kp, kt, kr at any temperature from the ratios:
        ω = kp/sqrt(kt) = A_omega * exp(-Ea_omega / RT)   →   kt = (kp / ω)²
        Ctr = A_Ctr * exp(-Ea_Ctr / RT)                   →   kr = Ctr * kp
    """

    def __init__(self, A_omega_init, Ea_omega_init, A_Ctr_init, Ea_Ctr_init, optimize_Ea=False):
        super().__init__()

        # Learnable: pre-exponentials in log-space (always optimized)
        self.ln_A_omega = nn.Parameter(torch.tensor(np.log(A_omega_init), dtype=torch.float64))
        self.ln_A_Ctr = nn.Parameter(torch.tensor(np.log(A_Ctr_init), dtype=torch.float64))

        # Learnable or fixed: activation energies
        if optimize_Ea:
            self.Ea_omega = nn.Parameter(torch.tensor(Ea_omega_init, dtype=torch.float64))
            self.Ea_Ctr = nn.Parameter(torch.tensor(Ea_Ctr_init, dtype=torch.float64))
        else:
            # Register as buffers (saved with model but not optimized)
            self.register_buffer('Ea_omega', torch.tensor(Ea_omega_init, dtype=torch.float64))
            self.register_buffer('Ea_Ctr', torch.tensor(Ea_Ctr_init, dtype=torch.float64))

        # Learnable: initiator efficiency and coupling fraction
        # Parameterized via sigmoid to enforce physical bounds:
        #   f  = F_LO + (F_HI - F_LO) * sigmoid(raw_f)    ∈ [0.3, 0.7]
        #   fc = FC_LO + (FC_HI - FC_LO) * sigmoid(raw_fc) ∈ [0.0, 0.8]
        # Initial raw values computed from inverse sigmoid of the initial guess
        f_init = F_INITIATOR   # 0.5
        fc_init = F_COUPLING   # 0.5
        self.raw_f = nn.Parameter(torch.tensor(
            np.log((f_init - F_LO) / (F_HI - f_init)), dtype=torch.float64))
        self.raw_fc = nn.Parameter(torch.tensor(
            np.log((fc_init - FC_LO) / (FC_HI - fc_init)), dtype=torch.float64))

        # Fixed constants (registered as buffers)
        self.register_buffer('Ap_kp', torch.tensor(AP_KP, dtype=torch.float64))
        self.register_buffer('Ea_kp', torch.tensor(EA_KP, dtype=torch.float64))
        self.register_buffer('Ap_kd', torch.tensor(AP_KD, dtype=torch.float64))
        self.register_buffer('Ea_kd', torch.tensor(EA_KD, dtype=torch.float64))
        self.register_buffer('R', torch.tensor(R_GAS, dtype=torch.float64))
        self.register_buffer('MW_M', torch.tensor(MW_MONOMER, dtype=torch.float64))
        self.register_buffer('MW_R', torch.tensor(MW_RAFT, dtype=torch.float64))

    def get_f_fc(self):
        """Compute bounded f and fc from raw (unconstrained) parameters."""
        f = F_LO + (F_HI - F_LO) * torch.sigmoid(self.raw_f)
        fc = FC_LO + (FC_HI - FC_LO) * torch.sigmoid(self.raw_fc)
        return f, fc

    def compute_rate_constants(self, T_celsius):
        """
        Compute kp, kt, kr, kd at temperature T [°C].

        Returns dict of tensors (same interface as config.calculate_rate_constants).
        """
        T = T_celsius.double() + 273.15

        # kp: fixed
        kp = self.Ap_kp * torch.exp(-self.Ea_kp / (self.R * T))

        # kd: fixed
        kd = self.Ap_kd * torch.exp(-self.Ea_kd / (self.R * T))

        # ω = kp/√kt from Arrhenius form
        A_omega = torch.exp(self.ln_A_omega)
        omega = A_omega * torch.exp(-self.Ea_omega / (self.R * T))

        # Clamp ω to physical bounds (differentiable soft clamp)
        omega = torch.clamp(omega, min=OMEGA_BOUNDS[0], max=OMEGA_BOUNDS[1])

        # kt = (kp / ω)²
        kt = (kp / omega) ** 2

        # Ctr = kr/kp from Arrhenius form
        A_Ctr = torch.exp(self.ln_A_Ctr)
        Ctr = A_Ctr * torch.exp(-self.Ea_Ctr / (self.R * T))

        # Clamp Ctr to physical bounds
        Ctr = torch.clamp(Ctr, min=CTR_BOUNDS[0], max=CTR_BOUNDS[1])

        # kr = Ctr * kp
        kr = Ctr * kp

        return {'kp': kp, 'kt': kt, 'kr': kr, 'kd': kd}

    def forward(self, inputs):
        """
        Compute RAFT model outputs for a batch of inputs.

        Parameters
        ----------
        inputs : torch.Tensor, shape (N, 5), dtype float64
            Columns: [M0, R0, I0, T_celsius, t]

        Returns
        -------
        torch.Tensor, shape (N, 3)
            Columns: [X, Mn, PDI]
        """

        M0 = inputs[:, 0]
        R0 = inputs[:, 1]
        I0 = inputs[:, 2]
        T_celsius = inputs[:, 3]
        t = inputs[:, 4]

        # Compute rate constants from learnable Arrhenius ratios
        rc = self.compute_rate_constants(T_celsius)

        # Get learnable f and fc
        f, fc = self.get_f_fc()

        # Call the shared kinetic model with injected rate constants and f/fc
        X, Mn, PDI, LF = raft_model_torch(M0, R0, I0, T_celsius, t, rate_constants=rc, f_fc=(f, fc))

        return torch.stack([X, Mn, PDI], dim=1)

    def get_calibration_factors(self, T_celsius=90.0):
        """
        Back-calculate what calib_kt and calib_kr correspond to at a given T.

        Useful for updating config.py after optimization.
        """
        T = torch.tensor(T_celsius, dtype=torch.float64)
        rc = self.compute_rate_constants(T)

        kp_val = rc['kp'].item()
        kt_val = rc['kt'].item()
        kr_val = rc['kr'].item()

        # Original (uncalibrated) rate constants
        T_K = T_celsius + 273.15
        kt_base = A_KT * np.exp(-EA_KT / (R_GAS * T_K))
        kr_base = A_KR * np.exp(-EA_KR / (R_GAS * T_K))

        calib_kt = kt_val / kt_base
        calib_kr = kr_val / kr_base

        f, fc = self.get_f_fc()

        return {
            'calib_kt': calib_kt,
            'calib_kr': calib_kr,
            'kp': kp_val,
            'kt': kt_val,
            'kr': kr_val,
            'omega': kp_val / np.sqrt(kt_val),
            'Ctr': kr_val / kp_val,
            'f': f.item(),
            'fc': fc.item(),
        }

    def get_arrhenius_params(self):
        """
        Extract the optimized Arrhenius parameters for reporting.

        Returns dict with A and Ea for both ratios, plus the implied
        individual rate constant parameters.
        """
        A_omega = np.exp(self.ln_A_omega.item())
        A_Ctr = np.exp(self.ln_A_Ctr.item())
        Ea_omega = self.Ea_omega.item()
        Ea_Ctr = self.Ea_Ctr.item()

        # Back-calculate individual Arrhenius params
        # A_omega = Ap_kp / sqrt(Ap_kt)  →  Ap_kt = (Ap_kp / A_omega)²
        Ap_kt = (AP_KP / A_omega) ** 2
        # Ea_omega = Ea_p - 0.5*Ea_t  →  Ea_t = 2*(Ea_p - Ea_omega)
        Ea_t = 2.0 * (EA_KP - Ea_omega)

        # A_Ctr = Ap_kr / Ap_kp  →  Ap_kr = A_Ctr * Ap_kp
        Ap_kr = A_Ctr * AP_KP
        # Ea_Ctr = Ea_r - Ea_p  →  Ea_r = Ea_Ctr + Ea_p
        Ea_r = Ea_Ctr + EA_KP

        return {
            'A_omega': A_omega, 'Ea_omega': Ea_omega,
            'A_Ctr': A_Ctr, 'Ea_Ctr': Ea_Ctr,
            'Ap_kt': Ap_kt, 'Ea_kt': Ea_t,
            'Ap_kr': Ap_kr, 'Ea_kr': Ea_r,
            'Ap_kp': AP_KP, 'Ea_kp': EA_KP,
        }


# ============================================================================
# DATA LOADING
# ============================================================================

def load_data(filepath):
    """Load experimental data and return inputs/outputs as float64 tensors."""
    raw = torch.load(filepath, weights_only=False)
    inputs = raw['inputs'].double()       # (N, 5): [M0, R0, I0, T, t]
    outputs = raw['outputs'].double()     # (N, 4): [X, Mn, PDI, LF]

    # Extract measured outputs: X, Mn, PDI
    X_exp = outputs[:, 0]
    Mn_exp = outputs[:, 1]
    PDI_exp = outputs[:, 2]
    targets = torch.stack([X_exp, Mn_exp, PDI_exp], dim=1)  # (N, 3)

    n_exp = inputs.shape[0]
    temps = inputs[:, 3].unique()

    print(f"Loaded {n_exp} experiments from {filepath}")
    print(f"  Temperatures: {sorted(temps.tolist())} °C")
    print(f"  X range:   [{X_exp.min():.4f}, {X_exp.max():.4f}]")
    print(f"  Mn range:  [{Mn_exp.min():.0f}, {Mn_exp.max():.0f}]")
    print(f"  PDI range: [{PDI_exp.min():.3f}, {PDI_exp.max():.3f}]")

    return inputs, targets, n_exp


# ============================================================================
# LOSS FUNCTION
# ============================================================================

def compute_loss(predictions, targets, pdi_mask, scale_factors):
    """
    Weighted MSE loss across X, Mn, PDI with PDI validity masking.

    Each output is normalized by its scale factor (range of experimental data)
    to make the loss contributions comparable.

    Parameters
    ----------
    predictions : torch.Tensor, shape (N, 3)  [X, Mn, PDI]
    targets     : torch.Tensor, shape (N, 3)
    pdi_mask    : torch.Tensor, shape (N,), bool
        True = this sample's PDI is valid for loss computation.
    scale_factors : torch.Tensor, shape (3,)
        Normalization scale for each output.
    """
    residuals = (predictions - targets) / scale_factors  # normalized residuals

    # X loss: all samples
    loss_X = W_X * (residuals[:, 0] ** 2).mean()

    # Mn loss: all samples
    loss_Mn = W_MN * (residuals[:, 1] ** 2).mean()

    # PDI loss: only valid samples (X >= PDI_VALID_MIN_X)
    if pdi_mask.any():
        loss_PDI = W_PDI * (residuals[pdi_mask, 2] ** 2).mean()
    else:
        loss_PDI = torch.tensor(0.0, dtype=predictions.dtype)

    return loss_X + loss_Mn + loss_PDI, loss_X, loss_Mn, loss_PDI


# ============================================================================
# MAIN OPTIMIZATION
# ============================================================================

def run_calibration():
    """Run the full calibration optimization."""

    print("\n" + "=" * 70)
    print("  RATE CONSTANT CALIBRATION VIA BACKPROPAGATION")
    print("=" * 70)

    # Load data
    inputs, targets, n_exp = load_data(DATA_FILE)

    # PDI validity mask
    X_exp = targets[:, 0]
    pdi_mask = X_exp >= PDI_VALID_MIN_X
    n_pdi_masked = (~pdi_mask).sum().item()
    print(f"\nPDI validity: {n_pdi_masked}/{n_exp} samples excluded (X < {PDI_VALID_MIN_X})")

    # Scale factors for loss normalization (range of each output)
    scale_factors = torch.tensor([
        targets[:, 0].max() - targets[:, 0].min() + 1e-6,  # X range
        targets[:, 1].max() - targets[:, 1].min() + 1e-6,  # Mn range
        targets[:, 2].max() - targets[:, 2].min() + 1e-6,  # PDI range
    ], dtype=torch.float64)
    print(f"Scale factors: X={scale_factors[0]:.4f}, Mn={scale_factors[1]:.0f}, PDI={scale_factors[2]:.4f}")

    # Check temperature diversity
    temps = inputs[:, 3].unique()
    if len(temps) == 1 and OPTIMIZE_EA:
        print("\n  WARNING: Only 1 temperature in data - cannot independently")
        print("  identify A and Ea. Setting OPTIMIZE_EA = False.")
        optimize_Ea = False
    else:
        optimize_Ea = OPTIMIZE_EA
    if len(temps) > 1:
        print(f"\n  Multi-temperature data detected ({len(temps)} temperatures).")
        print(f"  Ea optimization: {'ENABLED' if optimize_Ea else 'DISABLED'}")

    # Initialize model
    model = RAFTCalibrationModel(
        A_omega_init=_A_OMEGA_INIT,
        Ea_omega_init=_EA_OMEGA_INIT,
        A_Ctr_init=_A_CTR_INIT,
        Ea_Ctr_init=_EA_CTR_INIT,
        optimize_Ea=optimize_Ea,
    )

    # Print initial predictions
    with torch.no_grad():
        pred_init = model(inputs)
        loss_init, lx, lm, lp = compute_loss(pred_init, targets, pdi_mask, scale_factors)
    print(f"\nInitial loss: {loss_init.item():.6f}  (X: {lx.item():.6f}, Mn: {lm.item():.6f}, PDI: {lp.item():.6f})")

    # Optimizer (only nn.Parameters are optimized)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    # Optional: learning rate scheduler for better convergence
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=500, min_lr=1e-6)

    # ---- Training loop ----
    print(f"\nOptimizing ({N_ITERS} iterations, lr={LR})...")
    print(f"{'Iter':>6} {'Loss':>12} {'Loss_X':>10} {'Loss_Mn':>10} {'Loss_PDI':>10} {'ω':>10} {'Ctr':>10} {'f':>8} {'fc':>8} {'lr':>10}")
    print("-" * 115)

    loss_history = []

    for i in range(N_ITERS):
        optimizer.zero_grad()
        predictions = model(inputs)
        loss, lx, lm, lp = compute_loss(predictions, targets, pdi_mask, scale_factors)
        loss.backward()
        optimizer.step()
        scheduler.step(loss.item())

        loss_history.append(loss.item())

        if (i + 1) % PRINT_EVERY == 0 or i == 0:
            # Current ratio values at 90°C (or first temperature in data)
            T_report = temps[0].item()
            with torch.no_grad():
                rc = model.compute_rate_constants(torch.tensor(T_report, dtype=torch.float64))
                omega_val = rc['kp'].item() / np.sqrt(rc['kt'].item())
                ctr_val = rc['kr'].item() / rc['kp'].item()
                f_val, fc_val = model.get_f_fc()
                f_val, fc_val = f_val.item(), fc_val.item()
            cur_lr = optimizer.param_groups[0]['lr']
            print(f"{i + 1:>6} {loss.item():>12.6f} {lx.item():>10.6f} {lm.item():>10.6f} "
                  f"{lp.item():>10.6f} {omega_val:>10.4f} {ctr_val:>10.4f} {f_val:>8.4f} {fc_val:>8.4f} {cur_lr:>10.2e}")

    # ---- Final results ----
    print("\n" + "=" * 70)
    print("  OPTIMIZATION COMPLETE")
    print("=" * 70)

    # Final loss
    with torch.no_grad():
        pred_final = model(inputs)
        loss_final, lx, lm, lp = compute_loss(pred_final, targets, pdi_mask, scale_factors)
    print(f"\nFinal loss: {loss_final.item():.6f}  (X: {lx.item():.6f}, Mn: {lm.item():.6f}, PDI: {lp.item():.6f})")
    print(f"Improvement: {(1 - loss_final.item()/loss_init.item()) * 100:.1f}%")

    # Arrhenius parameters
    arrh = model.get_arrhenius_params()
    print(f"\n--- Optimized Arrhenius Parameters ---")
    print(f"\n  ω = kp/√kt (kinetic parameter):")
    print(f"    A_omega  = {arrh['A_omega']:.6e}")
    print(f"    Ea_omega = {arrh['Ea_omega']:.1f} J/mol  {'(optimized)' if optimize_Ea else '(fixed)'}")
    print(f"\n  Transfer constant Ctr = kr/kp:")
    print(f"    A_Ctr    = {arrh['A_Ctr']:.6e}")
    print(f"    Ea_Ctr   = {arrh['Ea_Ctr']:.1f} J/mol  {'(optimized)' if optimize_Ea else '(fixed)'}")

    print(f"\n--- Implied Individual Rate Constants ---")
    print(f"  kp: Ap = {arrh['Ap_kp']:.4e},  Ea = {arrh['Ea_kp']:.0f} J/mol  (FIXED)")
    print(f"  kt: Ap = {arrh['Ap_kt']:.4e},  Ea = {arrh['Ea_kt']:.0f} J/mol")
    print(f"  kr: Ap = {arrh['Ap_kr']:.4e},  Ea = {arrh['Ea_kr']:.0f} J/mol")

    # Calibration factors at each temperature in the data
    print(f"\n--- Rate Constants & Calibration Factors ---")
    for T_val in sorted(temps.tolist()):
        cal = model.get_calibration_factors(T_val)
        print(f"\n  T = {T_val:.0f} °C:")
        print(f"    kp          = {cal['kp']:.2e} L/(mol·s)")
        print(f"    kt          = {cal['kt']:.2e} L/(mol·s)   (calib_kt = {cal['calib_kt']:.2f})")
        print(f"    kr          = {cal['kr']:.2e} L/(mol·s)   (calib_kr = {cal['calib_kr']:.2f})")
        print(f"    ω = kp/√kt  = {cal['omega']:.4f}")
        print(f"    Ctr = kr/kp = {cal['Ctr']:.4f}")

    # Optimized physical constants
    cal = model.get_calibration_factors(temps[0].item())
    print(f"\n--- Optimized Physical Constants ---")
    print(f"  f  (initiator efficiency) = {cal['f']:.4f}  (bounds: [{F_LO}, {F_HI}], initial: {F_INITIATOR})")
    print(f"  fc (coupling fraction)    = {cal['fc']:.4f}  (bounds: [{FC_LO}, {FC_HI}], initial: {F_COUPLING})")

    # ---- Per-sample comparison ----
    with torch.no_grad():
        pred_np = pred_final.numpy()
        targ_np = targets.numpy()

    rmse_X = np.sqrt(np.mean((pred_np[:, 0] - targ_np[:, 0])**2))
    rmse_Mn = np.sqrt(np.mean((pred_np[:, 1] - targ_np[:, 1])**2))
    rmse_PDI_all = np.sqrt(np.mean((pred_np[:, 2] - targ_np[:, 2])**2))
    mask_np = pdi_mask.numpy()
    if mask_np.any():
        rmse_PDI_valid = np.sqrt(np.mean((pred_np[mask_np, 2] - targ_np[mask_np, 2])**2))
    else:
        rmse_PDI_valid = float('nan')

    print(f"\n--- RMSE ---")
    print(f"  X:   {rmse_X:.6f}")
    print(f"  Mn:  {rmse_Mn:.2f} g/mol")
    print(f"  PDI: {rmse_PDI_all:.4f} (all samples)")
    print(f"  PDI: {rmse_PDI_valid:.4f} (valid samples, X >= {PDI_VALID_MIN_X})")

    # ---- Plots ----
    # 1. Loss history
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.semilogy(loss_history)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Loss (log scale)')
    ax.set_title('Calibration Loss History')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/calibration/loss_history.png', dpi=150)
    print(f"\n  Saved: results/calibration/loss_history.png")
    plt.close()

    # 2. Parity plots
    output_names = ['X', 'Mn', 'PDI']
    output_units = ['Conversion', '$M_n$ [g/mol]', 'Dispersity (Đ)']

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for j, (name, unit) in enumerate(zip(output_names, output_units)):
        ax = axes[j]
        exp = targ_np[:, j]
        pred = pred_np[:, j]

        ax.scatter(exp, pred, c='steelblue', s=40, alpha=0.7, linewidths=0.3)
        vmin, vmax = min(exp.min(), pred.min()), max(exp.max(), pred.max())
        margin = (vmax - vmin) * 0.05
        ax.plot([vmin - margin, vmax + margin], [vmin - margin, vmax + margin],
                'k--', linewidth=1, alpha=0.5)

        if j == 2 and n_pdi_masked > 0:
            # Highlight masked PDI points
            ax.scatter(exp[~mask_np], pred[~mask_np], c='red', s=40, alpha=0.7,
                       linewidths=0.3, marker='x', label=f'X < {PDI_VALID_MIN_X}')
            ax.legend(fontsize=8)

        rmse = np.sqrt(np.mean((exp - pred)**2))
        ax.set_xlabel(f'Experimental {unit}')
        ax.set_ylabel(f'Model {unit}')
        ax.set_title(f'{name}  (RMSE = {rmse:.4f})')
        ax.set_aspect('equal', adjustable='box')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('results/calibration/parity_calibrated.png', dpi=150, bbox_inches='tight')
    print(f"  Saved: results/calibration/parity_calibrated.png")
    plt.close()

    # 3. Save checkpoint
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'arrhenius_params': arrh,
        'loss_history': loss_history,
        'final_loss': loss_final.item(),
        'settings': {
            'optimize_Ea': optimize_Ea,
            'lr': LR,
            'n_iters': N_ITERS,
            'w_X': W_X, 'w_Mn': W_MN, 'w_PDI': W_PDI,
            'PDI_VALID_MIN_X': PDI_VALID_MIN_X,
        },
        'rmse': {'X': rmse_X, 'Mn': rmse_Mn, 'PDI_all': rmse_PDI_all, 'PDI_valid': rmse_PDI_valid},
    }
    torch.save(checkpoint, 'results/calibration/calibration_checkpoint.pt')
    print(f"  Saved: results/calibration/calibration_checkpoint.pt")

    # 4. Save per-sample results to Excel
    df = pd.DataFrame({
        'M0': inputs[:, 0].numpy(),
        'R0': inputs[:, 1].numpy(),
        'I0': inputs[:, 2].numpy(),
        'T': inputs[:, 3].numpy(),
        't': inputs[:, 4].numpy(),
        'X_exp': targ_np[:, 0],
        'X_model': pred_np[:, 0],
        'Mn_exp': targ_np[:, 1],
        'Mn_model': pred_np[:, 1],
        'PDI_exp': targ_np[:, 2],
        'PDI_model': pred_np[:, 2],
        'PDI_valid': mask_np,
    })
    df.to_excel('results/calibration/calibration_results.xlsx', index=False)
    print(f"  Saved: results/calibration/calibration_results.xlsx")

    print("\n" + "=" * 70)
    print("  CALIBRATION COMPLETE")
    print("=" * 70)

    return model


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    model = run_calibration()
