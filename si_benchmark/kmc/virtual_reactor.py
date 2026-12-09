"""Virtual reactor: one kMC run of the RAFT polymerization of MMA in toluene (AIBN, 90 C).

A virtual experiment returns the noise-free conversion X, number-average molar mass Mn,
dispersity D and the two objectives F and Rate. `measure` adds measurement noise.
Units: mol/L, s, K, g/mol, mg/min.

Mn and D use the same chain population and basis as the analytical kinetic model:
the unreacted initial RAFT agent counts as chains of length 0, and D is on a
chain-length basis (see `chain_moments`).
"""
import numpy as np

from kmc.kmc_raft import kMC_simulator

MW_M, MW_RAFT = 100.12, 317.57          # g/mol, monomer and RAFT end group
BULK = dict(M=9.36, S=9.40, I=6.70, RAFT=3.15)   # mol/L of the pure components
RAFT0, T_K = 0.13, 363.15               # mol/L, K (90 C)
V_REACTOR = 0.589e-3                    # L
MN_TARGET, D_TARGET = 2000.0, 1.0
V_MC, MAXLEN = 2.5e-19, 300             # kMC volume (L) and longest tracked chain
NOISE = dict(X=0.015, Mn_rel=0.04, D=0.02)  # measurement noise (standard deviations)


def solvent_conc(cM0, cI0, cRAFT0):
    """Toluene fills the volume left by monomer, initiator and RAFT agent."""
    vol = cM0 / BULK['M'] + cI0 / BULK['I'] + cRAFT0 / BULK['RAFT']
    return max(0.0, 1.0 - vol) * BULK['S']


def objectives(Mn, D, X, cM0, tau_s):
    F = np.sqrt((Mn / MN_TARGET - 1) ** 2 + (D / D_TARGET - 1) ** 2)
    rate = cM0 * MW_M * X * V_REACTOR * 1000.0 / (tau_s / 60.0)   # mg/min
    return F, rate


def chain_moments(dist, n_chains, n_raft0):
    """Mn and D from the kMC chain-length distribution.

    dist: distribution of dead and dormant chains (length >= 1), normalized per sample.
    n_chains, n_raft0: number of these chains and of unreacted initial RAFT agent per sample.
    Population: the chains plus the unreacted agent, counted as chains of length 0.
      xn = sum(i n_i) / (sum(n_i) + n_raft0),  Mn = xn MW_M + MW_RAFT,
      D = xw / xn with xw = sum(i^2 n_i) / sum(i n_i)  (chain-length basis).
    Samples are only logged when n_chains > 0, so there is no division by zero.
    """
    i = np.arange(1, dist.shape[-1] + 1)
    m0 = dist.sum(-1)
    m1 = (dist * i).sum(-1)
    m2 = (dist * i ** 2).sum(-1)
    r0 = np.asarray(n_raft0, float) / np.asarray(n_chains, float)   # unreacted agent per chain
    xn = m1 / (m0 + r0 * m0)
    Mn = xn * MW_M + MW_RAFT
    D = (m2 / m1) / xn
    return Mn, D


def run_trajectory(cM0, cI0, tau_max_s, logtime=2.0, seed=None, cRAFT0=RAFT0, v_mc=V_MC):
    """One kMC run from 0 to tau_max_s. Returns arrays t (s), X, Mn, D."""
    sim = kMC_simulator(cM0, cI0, cRAFT0, v_mc, MAXLEN, logtime, tau_max_s, T_K,
                        cS0=solvent_conc(cM0, cI0, cRAFT0), seed=seed)
    t, X, _xn, dist, _living, n_raft0 = sim.Run_simulation()
    if len(t) == 0:
        return dict(t=t, X=X, Mn=X, D=X)
    Mn, D = chain_moments(dist, sim.n_chains, n_raft0)
    return dict(t=t, X=X, Mn=Mn, D=D)


def run_reaction(cM0, cI0, tau_s, seed=None, cRAFT0=RAFT0):
    """Virtual experiment at residence time tau_s. Noise-free kMC values."""
    # At very short tau with little initiator, the small kMC volume can see no initiation
    # at all (no chains, empty output). The run is then repeated with a 10x larger volume.
    v = V_MC
    for _ in range(4):
        tr = run_trajectory(cM0, cI0, tau_s, logtime=tau_s, seed=seed, cRAFT0=cRAFT0, v_mc=v)
        if len(tr['X']):
            break
        v *= 10
    else:
        raise RuntimeError(f'kMC gave no chains: cM0={cM0}, cI0={cI0}, tau_s={tau_s}')
    X, Mn, D = tr['X'][-1], tr['Mn'][-1], tr['D'][-1]
    F, rate = objectives(Mn, D, X, cM0, tau_s)
    return dict(t=tr['t'][-1], X=X, Mn=Mn, D=D, F=F, Rate=rate)


def measure(res, rng):
    """Add measurement noise (what the surrogate models see)."""
    X = float(np.clip(res['X'] + rng.normal(0, NOISE['X']), 0, 1))
    Mn = res['Mn'] * (1 + rng.normal(0, NOISE['Mn_rel']))
    D = max(1.0, res['D'] + rng.normal(0, NOISE['D']))
    return dict(X=X, Mn=Mn, D=D)


def from_design(tau_min, R1, R2):
    """Design variables -> concentrations and time. R1 = [RAFT]0/[I]0, R2 = [M]0/[RAFT]0."""
    return R2 * RAFT0, RAFT0 / R1, tau_min * 60.0
