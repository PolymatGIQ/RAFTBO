"""Design space, log normalization and the two objectives.

Design variables: residence time tau (min), R1 = [RAFT]0/[I]0 and R2 = [M]0/[RAFT]0.
All models and the optimization work in the log-normalized unit box.
"""
import numpy as np

RAFT0 = 0.13                # mol/L
TEMP = 90.0                 # C
V_REACTOR = 0.589e-3        # L
MW_MONOMER = 100.12         # g/mol
MN_TARGET, D_TARGET = 2000.0, 1.0

BOUNDS = {'tau_min': (0.1, 20.0), 'R1': (0.5, 10.0), 'R2': (15.0, 36.0)}
NAMES = ('tau_min', 'R1', 'R2')
LO = np.log([BOUNDS[k][0] for k in NAMES])
HI = np.log([BOUNDS[k][1] for k in NAMES])


def to_unit(tau_min, R1, R2):
    """Physical values -> log-normalized [0, 1]^3, shape (N, 3)."""
    Z = np.log(np.column_stack([tau_min, R1, R2]).astype(float))
    return (Z - LO) / (HI - LO)


def from_unit(U):
    """Log-normalized [0, 1]^3 -> (tau_min, R1, R2)."""
    P = np.exp(LO + np.asarray(U, float) * (HI - LO))
    return P[:, 0], P[:, 1], P[:, 2]


def compute_F(Mn, D):
    """Distance to the target (Mn = 2000 g/mol, D = 1). Lower is better."""
    return np.sqrt((np.asarray(Mn) / MN_TARGET - 1) ** 2 + (np.asarray(D) / D_TARGET - 1) ** 2)


def compute_rate(X, R2, tau_min):
    """Polymer production rate = [M]0 * MW * X * V / tau, in mg/min. Higher is better."""
    M0 = np.asarray(R2) * RAFT0
    return np.asarray(X) * M0 * V_REACTOR * MW_MONOMER * 1000.0 / np.asarray(tau_min)
