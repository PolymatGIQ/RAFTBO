"""Constants of the analytical kinetic model and of its refit (MMA in toluene, AIBN, 90 C).

kp, kd and the starting kt are MMA and AIBN literature values (the same values as in the kMC).
The starting Ctr, f and fc differ from the kMC values on purpose (kMC: Ctr 140, f 0.6, fc 0.32),
so the refit has to find them from the data.

The kinetic code never reads these globals at import. Every model gets a parameter
dict (see `base_params`), so a refit simply returns a new dict.
"""
import numpy as np

R_GAS = 8.314               # J/(mol K)
MW_MONOMER = 100.12         # MMA, g/mol
MW_RAFT = 317.57            # RAFT end group, g/mol
F_INITIATOR = 0.5           # starting initiator efficiency f
F_COUPLING = 0.5            # starting fraction of termination by combination fc
CTR_START = 40.0            # starting Ctr = kr/kp

# Propagation (MMA)
AP_KP = 10 ** 6.427         # L/(mol s)
EA_KP = 22360.0             # J/mol

# Termination, starting value
AP_KT = 1.1e9               # L/(mol s)
EA_KT = 10320.0             # J/mol

# Effective RAFT transfer kr = Ctr * kp. Same Ea as kp, so Ctr does not depend on T.
EA_KR = EA_KP
AP_KR = CTR_START * AP_KP

# AIBN decomposition
AP_KD = 2.89e15             # 1/s
EA_KD = 130230.0            # J/mol

# Outputs of the analytical model, always in this order (LF = living fraction, not measured)
ALL_OUTPUT_NAMES = ['X', 'Mn', 'PDI', 'LF']
OUTPUT_MEASURED = [True, True, True, False]
ACTIVE_INDICES = [0, 1, 2, 3]
ACTIVE_OUTPUT_NAMES = list(ALL_OUTPUT_NAMES)
MEASURED_INDICES = [i for i, m in enumerate(OUTPUT_MEASURED) if m]
MEASURED_OUTPUT_NAMES = [ACTIVE_OUTPUT_NAMES[i] for i in MEASURED_INDICES]
N_OUTPUTS_PCINN = len(ACTIVE_INDICES)
PDI_MEASURED_IDX = MEASURED_OUTPUT_NAMES.index('PDI')
# Dispersity data with X below this value are left out of training and refit: the
# dispersity equation assumes the RAFT main equilibrium, which does not hold at very low X.
PDI_VALID_MIN_X = 0.1

# Refit bounds
OMEGA_BOUNDS = (0.1, 15.0)
CTR_BOUNDS = (1.0, 200.0)
F_LO, F_HI = 0.3, 0.7
FC_LO, FC_HI = 0.0, 0.8

# Refit settings
CALIB_ITERS = 1000
CALIB_LR = 0.005
W_X, W_MN, W_PDI = 3.0, 4.0, 0.3


def base_params():
    """Kinetic parameter dict used by kinetic_model.raft_model_torch (before any refit)."""
    return dict(AP_KP=AP_KP, EA_KP=EA_KP, AP_KT=AP_KT, EA_KT=EA_KT,
                AP_KR=AP_KR, EA_KR=EA_KR, AP_KD=AP_KD, EA_KD=EA_KD,
                f=F_INITIATOR, fc=F_COUPLING,
                MW_MONOMER=MW_MONOMER, MW_RAFT=MW_RAFT)


def rate_constants(T_celsius, p):
    """kp, kt, kr, kd at T (torch tensor, Celsius) from a parameter dict."""
    import torch
    T = T_celsius + 273.15
    kp = p['AP_KP'] * torch.exp(torch.tensor(-p['EA_KP'] / R_GAS) / T)
    kt = p['AP_KT'] * torch.exp(torch.tensor(-p['EA_KT'] / R_GAS) / T)
    kr = p['AP_KR'] * torch.exp(torch.tensor(-p['EA_KR'] / R_GAS) / T)
    kd = p['AP_KD'] * torch.exp(torch.tensor(-p['EA_KD'] / R_GAS) / T)
    return {'kp': kp, 'kt': kt, 'kr': kr, 'kd': kd}


def omega_ctr_at(T_celsius, p):
    """omega = kp/sqrt(kt) and Ctr = kr/kp at T (floats)."""
    T = T_celsius + 273.15
    kp = p['AP_KP'] * np.exp(-p['EA_KP'] / (R_GAS * T))
    kt = p['AP_KT'] * np.exp(-p['EA_KT'] / (R_GAS * T))
    kr = p['AP_KR'] * np.exp(-p['EA_KR'] / (R_GAS * T))
    return kp / np.sqrt(kt), kr / kp
