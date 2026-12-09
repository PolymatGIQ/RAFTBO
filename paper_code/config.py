"""
Configuration for RAFT Polymerization Modeling

Contains Arrhenius parameters, physical constants, perturbation factors, output configuration, and a function to calculate rate constants.
To switch to a different monomer/initiator/RAFT system, update the Arrhenius parameters and physical constants below.
To control which outputs are used in training, modify the OUTPUT_ACTIVE and OUTPUT_MEASURED lists.

Date: 2026-03-05
"""

import torch
import numpy as np


# ============================================================================
# PHYSICAL CONSTANTS
# ============================================================================

R_GAS = 8.314          # Universal gas constant [J/(mol·K)]
MW_MONOMER = 116.12    # Monomer molecular weight [g/mol]
MW_RAFT = 317.57       # RAFT agent molecular weight [g/mol]
F_INITIATOR = 0.5      # Initiator efficiency factor [-] (starting value, refitted)
F_COUPLING = 0.5       # Coupling fraction for termination [-]

# ============================================================================
# ARRHENIUS PARAMETERS
# ============================================================================
"""
SYSTEM
solvent:    1,4-Dioxane
monomer:    2-Hydroxyethyl acrylate (HEA)
initiator:  Azobisisobutyronitrile (AIBN)
RAFT agent: Cyanomethyl dodecyl trithiocarbonate (CMDT)
"""

# Propagation                   kp = Ap * exp(-Ea_kp / (R * T))
A_KP = 1.72e7                   # Pre-exponential factor [L/(mol·s)]
EA_KP = 16800.0                 # Activation energy [J/mol]
calib_kp = 0.70                 # Calibration factor
AP_KP = A_KP * calib_kp         # Calibrated kp pre-exponential

# Termination                   kt = At * exp(-Ea_kt / (R * T))
A_KT = 1.0e9                    # Pre-exponential factor [L/(mol·s)]
EA_KT = 10000.0                 # Activation energy [J/mol]
calib_kt = 30.0                 # Calibration factor
AP_KT = A_KT * calib_kt         # Calibrated kt pre-exponential

# RAFT addition                 kr = Ar * exp(-Ea_kr / (R * T))
A_KR = 4.0e6                    # Pre-exponential factor [L/(mol·s)]
EA_KR = 15400.0                 # Activation energy [J/mol]
calib_kr = 80.0                 # Calibration factor
AP_KR = A_KR * calib_kr         # Calibrated kr pre-exponential

# Init. decomposition           kd = Ad * exp(-Ea_kd / (R * T))
EA_KD = 131000.0                # Activation energy [J/mol]
KD_REF = 3.8e-5                 # Reference kd at T_REF [1/s]
T_REF = 70 + 273.15             # Reference temperature [K] (70 °C)
AP_KD = KD_REF * np.exp(EA_KD / (R_GAS * T_REF))  # ≈ 3.4e15 s⁻¹ (log10 A ≈ 15.5)

# ============================================================================
# OUTPUT CONFIGURATION
# ============================================================================

# All possible outputs from raft_pytorch.py (always in this order)
ALL_OUTPUT_NAMES = ['X', 'Mn', 'PDI', 'LF']

# Which outputs to include in training/prediction (toggle on/off)
# True = included in all models, False = excluded entirely
OUTPUT_ACTIVE = [True, True, True, True]

# Which of the ACTIVE outputs have experimental data
# Only relevant for active outputs; must match length of active outputs
# True = has experimental data (used in data loss for both DDRNN and PCINN)
# False = no experimental data (PCINN uses derivative loss only, DDRNN excludes)
OUTPUT_MEASURED = [True, True, True, False]

# PDI validity domain
# The four-term RAFT dispersity equation assumes established RAFT main equilibrium.
# At very low conversion (X < ~0.05), chains are oligomeric and the RAFT pre-equilibrium
# (slow R-group fragmentation for CMDT) has not yet been replaced by the main equilibrium.
# The PDI equation produces unphysically large values in this regime.
# Data points with experimental X below this threshold will have their PDI excluded from the data loss during training
# (X and Mn are still trained on all points, their equations are valid everywhere).
PDI_VALID_MIN_X = 0.1  # Set to 0.0 to disable this masking.

# ---------- Derived helpers----------

# Indices into the full 4-output vector from raft_pytorch
ACTIVE_INDICES = [i for i, a in enumerate(OUTPUT_ACTIVE) if a]

# Names of active outputs
ACTIVE_OUTPUT_NAMES = [ALL_OUTPUT_NAMES[i] for i in ACTIVE_INDICES]

# Indices within the active outputs that have experimental data
MEASURED_INDICES = [i for i, m in enumerate(OUTPUT_MEASURED) if m]

# Names of measured (active) outputs
MEASURED_OUTPUT_NAMES = [ACTIVE_OUTPUT_NAMES[i] for i in MEASURED_INDICES]

# Number of outputs for each model type
N_OUTPUTS_THEORY = len(ACTIVE_INDICES)
N_OUTPUTS_PCINN = len(ACTIVE_INDICES)
N_OUTPUTS_DDRNN = len(MEASURED_INDICES)

# Index of PDI within the measured outputs list (for validity masking)
# Returns None if PDI is not a measured output
PDI_MEASURED_IDX = MEASURED_OUTPUT_NAMES.index('PDI') if 'PDI' in MEASURED_OUTPUT_NAMES else None
# Index of X (conversion) within the measured outputs list (for reading experimental X)
X_MEASURED_IDX = MEASURED_OUTPUT_NAMES.index('X') if 'X' in MEASURED_OUTPUT_NAMES else None


def validate_output_config():
    """Validate that OUTPUT_MEASURED length matches number of active outputs."""
    n_active = sum(OUTPUT_ACTIVE)
    if len(OUTPUT_MEASURED) != n_active:
        raise ValueError(
            f"OUTPUT_MEASURED has {len(OUTPUT_MEASURED)} entries but there are "
            f"{n_active} active outputs. They must match.\n"
            f"Active outputs: {ACTIVE_OUTPUT_NAMES}"
        )


validate_output_config()


# ============================================================================
# RATE CONSTANT CALCULATION
# ============================================================================

def calculate_rate_constants(T_celsius, perturbed=False):
    """
    Calculate rate constants at a given temperature.

    Parameters
    ----------
    T_celsius : torch.Tensor
        Temperature in degrees Celsius (scalar or batched).
    perturbed : bool
        If True, apply multiplicative perturbation factors.
        If False, return correct (nominal) rate constants.

    Returns
    -------
    dict
        {'kp': ..., 'kt': ..., 'kadd': ..., 'kd': ...} as torch tensors.
    """
    T = T_celsius + 273.15

    kp = AP_KP * torch.exp(torch.tensor(-EA_KP / R_GAS) / T)
    kt = AP_KT * torch.exp(torch.tensor(-EA_KT / R_GAS) / T)
    kr = AP_KR * torch.exp(torch.tensor(-EA_KR / R_GAS) / T)
    kd = AP_KD * torch.exp(torch.tensor(-EA_KD / R_GAS) / T)

    if perturbed:
        kp = kp * 1.5
        kt = kt * 1.5
        kr = kr * 1.5
        kd = kd * 1.5

    return {'kp': kp, 'kt': kt, 'kr': kr, 'kd': kd}