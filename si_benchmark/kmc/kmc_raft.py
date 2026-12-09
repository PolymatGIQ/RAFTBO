# -*- coding: utf-8 -*-
"""
Created on Fri Aug  9 14:04:36 2024

@author: sgkballn

Original author: Dr. Nicholas Ballard.

Modifications for the in silico benchmark:
- The final time point of a run (and the state at an early stop) is logged.
- The count of unreacted initial RAFT agent is logged at every sample and
  returned as a sixth output of Run_simulation. The number of chains per
  sample is kept in self.n_chains (the distribution output stays normalized).
  This lets the virtual reactor count the unreacted agent as chains of length 0.
- A run with no initiation is repeated with a larger simulation volume
  (in kmc/virtual_reactor.py, not in this file).
- The data-generation helper of the original file is not included.
"""

"""

Reaction scheme
----------------
 0   I               -> 2 Rx  (with probability f)  kd
 1   Rx + M          -> P1                          ki
 2   Pn + M          -> Pn+1                        kp
 3   Pn + Pm         -> D(n+m)                      ktc
 4   Pn + Pm         -> Dn + Dm                     ktd
 5   Pn + M          -> Dn + P1                     ktrM   (= CM*kp)
 6   Pn + S          -> Dn + P1                     ktrS   (= CS*kp)
 7   Pn + RAFT0      -> Int0(n)       [Pn-X*-R]     kadd0
 8   Int0(n)         -> Pn + RAFT0                  kfrag0_P
 9   Int0(n)         -> RAFT(n) + R*                kfrag0_R
10   R* + RAFT(m)    -> Int0(m)                     kaddR
11   R* + M          -> P1                          kreinit
12   Pn + RAFT(m)    -> Int(n,m)      [Pn-X*-Pm]    kadd
13   Int(n,m)        -> Pn + RAFT(m)  or  Pm + RAFT(n)   kfrag each
14   Pn + S          -> Dn            (no new chain) ktrS_deg (= CS_deg*kp)

"""
import numpy as np
from numba import njit

R_GAS = 8.314
N_A = 6.023E23

# integer state vector indices
I_, M_, S_, RAFT0_, RX_, RL_, NP_, NINT0_, NINT_, NDORM_ = range(10)
N_STATE = 10
# rate-constant vector indices (MC units)
(K_D, K_I, K_P, K_TC, K_TD, K_TRM, K_TRS, K_ADD0, K_FRAG0P, K_FRAG0R,
 K_ADDR, K_REINIT, K_ADD, K_FRAG, F_EFF, K_TRSDEG) = range(16)
N_K = 16
N_RXN = 15

REACTION_NAMES = ['decomposition', 'initiation', 'propagation',
                  'termination_comb', 'termination_disp',
                  'transfer_monomer', 'transfer_solvent',
                  'addition_RAFT0', 'frag_Int0_to_P', 'frag_Int0_to_R',
                  'addition_R_macroRAFT', 'reinitiation_R',
                  'addition_macroRAFT', 'frag_Int', 'transfer_solvent_degradative']

# ---------------------------------------------------------------------------
# Default kinetic parameters.
# Transfer and RAFT values are representative placeholders - replace them
# with values for your monomer / solvent / RAFT agent.
# ---------------------------------------------------------------------------
DEFAULT_PARAMS = dict(
    f=0.6,                 # initiator efficiency (fraction of decompositions giving 2 Rx)
    # termination (single, chain-length-independent kt = kt_A*exp(-kt_EaR/T))
    kt_A=1.1E9,            # L/mol/s
    kt_EaR=1241.,          # K
    frac_comb=0.32,        # fraction of termination by combination
    # chain transfer constants (k_tr / k_p)
    CM=5.1E-5,             # transfer to monomer (https://doi.org/10.1021/ma971323r)
    CS=5.61E-4,             # transfer to solvent (Polymer handbook)
    CS_deg=1.0E-3,         # degradative transfer to solvent (radical lost, no new chain)
    # main RAFT equilibrium
    Ctr_main=140.,         # effective k_tr/k_p of the macroRAFT; kadd = 2*Ctr_main*kp
    kfrag=1.0E5,           # s^-1, fragmentation of Pn-X*-Pm (per arm)
    # pre-equilibrium (initial RAFT agent)
    kadd0_rel=1.0,         # kadd0 = kadd0_rel * kadd
    kfrag0_P=1.0E5,        # s^-1, Pn-X*-R -> Pn + RAFT0
    kfrag0_R=5.0E5,        # s^-1, Pn-X*-R -> RAFT(n) + R*
    kaddR=None,            # L/mol/s, R* + RAFT(n); None -> kadd
    kreinit=None,          # L/mol/s, R* + M; None -> ki
)


# ---------------------------------------------------------------------------
# Numba kernels
# ---------------------------------------------------------------------------
@njit(cache=True)
def seed_numba(seed):
    np.random.seed(seed)


@njit(cache=True)
def pick_molecule(counts):
    """Pick a chain-length bin with probability proportional to its count."""
    r = np.random.randint(1, np.sum(counts) + 1)
    return np.searchsorted(np.cumsum(counts), r)


@njit(cache=True)
def kmc_run(n, k, macroP, macroD, macroRAFT, int0, intA, counter,
            time, t_stop, scale, max_events):
    """
    Run up to max_events kMC steps in place.
    Returns (time, status):
        0 reached t_stop, 1 initiator exhausted (nI<=10),
        2 intermediate storage full, 3 max_events done, 4 no possible reaction
    """
    maxlen = macroP.shape[0]
    last = maxlen - 1
    s = scale
    s2 = scale * scale
    R = np.zeros(N_RXN)

    for ev in range(max_events):
        if time >= t_stop:
            return time, 0
        if n[I_] <= 10:
            return time, 1
        if n[NINT0_] >= int0.shape[0] or n[NINT_] >= intA.shape[0]:
            return time, 2

        nP = float(n[NP_])
        nM = float(n[M_])

        R[0] = k[K_D] * n[I_]
        R[1] = k[K_I] * n[RX_] * nM
        R[2] = k[K_P] * nP * nM * s
        R[3] = k[K_TC] * nP * (nP - 1.0) * s2
        R[4] = k[K_TD] * nP * (nP - 1.0) * s2
        R[5] = k[K_TRM] * nP * nM * s
        R[6] = k[K_TRS] * nP * n[S_] * s
        R[7] = k[K_ADD0] * nP * n[RAFT0_] * s
        R[8] = k[K_FRAG0P] * n[NINT0_] * s
        R[9] = k[K_FRAG0R] * n[NINT0_] * s
        R[10] = k[K_ADDR] * n[RL_] * float(n[NDORM_])
        R[11] = k[K_REINIT] * n[RL_] * nM
        R[12] = k[K_ADD] * nP * n[NDORM_] * s
        R[13] = 2.0 * k[K_FRAG] * n[NINT_] * s
        R[14] = k[K_TRSDEG] * nP * n[S_] * s

        sumR = 0.0
        for j in range(N_RXN):
            sumR += R[j]
        if sumR <= 0.0:
            return time, 4

        r = np.random.random() * sumR
        rxn = N_RXN - 1
        acc = 0.0
        for j in range(N_RXN):
            acc += R[j]
            if r < acc:
                rxn = j
                break
        # guard: rounding at the top end must not select a zero-rate channel
        while R[rxn] <= 0.0 and rxn > 0:
            rxn -= 1

        time += -np.log(1.0 - np.random.random()) / sumR
        counter[rxn] += 1

        if rxn == 0:        # I -> 2Rx, radicals escape the cage with probability f
            n[I_] -= 1
            if np.random.random() <= k[F_EFF]:
                n[RX_] += 2
        elif rxn == 1:      # Rx + M -> P1
            n[RX_] -= 1
            n[M_] -= 1
            macroP[0] += 1
            n[NP_] += 1
        elif rxn == 2:      # propagation
            n[M_] -= 1
            a = pick_molecule(macroP)
            macroP[a] -= 1
            macroP[min(a + 1, last)] += 1
        elif rxn == 3 or rxn == 4:   # termination, two random radicals
            a = pick_molecule(macroP)
            macroP[a] -= 1
            b = pick_molecule(macroP)
            macroP[b] -= 1
            n[NP_] -= 2
            if rxn == 3:
                macroD[min(a + b + 1, last)] += 1
            else:
                macroD[a] += 1
                macroD[b] += 1
        elif rxn == 5:      # transfer to monomer
            a = pick_molecule(macroP)
            macroP[a] -= 1
            macroD[a] += 1
            macroP[0] += 1
            n[M_] -= 1
        elif rxn == 6:      # transfer to solvent
            a = pick_molecule(macroP)
            macroP[a] -= 1
            macroD[a] += 1
            macroP[0] += 1
            n[S_] -= 1
        elif rxn == 7:      # Pn + RAFT0 -> Int0(n)
            a = pick_molecule(macroP)
            macroP[a] -= 1
            n[NP_] -= 1
            n[RAFT0_] -= 1
            int0[n[NINT0_]] = a
            n[NINT0_] += 1
        elif rxn == 8 or rxn == 9:   # Int0 fragmentation
            jj = np.random.randint(0, n[NINT0_])
            a = int0[jj]
            int0[jj] = int0[n[NINT0_] - 1]
            n[NINT0_] -= 1
            if rxn == 8:    # back to Pn + RAFT0
                macroP[a] += 1
                n[NP_] += 1
                n[RAFT0_] += 1
            else:           # forward to RAFT(n) + R*
                macroRAFT[a] += 1
                n[NDORM_] += 1
                n[RL_] += 1
        elif rxn == 10:     # R* + RAFT(m) -> Int0(m)
            m = pick_molecule(macroRAFT)
            macroRAFT[m] -= 1
            n[NDORM_] -= 1
            n[RL_] -= 1
            int0[n[NINT0_]] = m
            n[NINT0_] += 1
        elif rxn == 11:     # R* + M -> P1
            n[RL_] -= 1
            n[M_] -= 1
            macroP[0] += 1
            n[NP_] += 1
        elif rxn == 12:     # Pn + RAFT(m) -> Int(n,m)
            a = pick_molecule(macroP)
            m = pick_molecule(macroRAFT)
            macroP[a] -= 1
            n[NP_] -= 1
            macroRAFT[m] -= 1
            n[NDORM_] -= 1
            intA[n[NINT_], 0] = a
            intA[n[NINT_], 1] = m
            n[NINT_] += 1
        elif rxn == 14:     # degradative transfer to solvent: Pn + S -> Dn
            a = pick_molecule(macroP)
            macroP[a] -= 1
            macroD[a] += 1
            n[NP_] -= 1
            n[S_] -= 1
        else:               # rxn 13: Int(n,m) fragmentation, either arm
            jj = np.random.randint(0, n[NINT_])
            arm = np.random.randint(0, 2)
            rad = intA[jj, arm]
            dorm = intA[jj, 1 - arm]
            intA[jj, 0] = intA[n[NINT_] - 1, 0]
            intA[jj, 1] = intA[n[NINT_] - 1, 1]
            n[NINT_] -= 1
            macroP[rad] += 1
            n[NP_] += 1
            macroRAFT[dorm] += 1
            n[NDORM_] += 1

    return time, 3


# ---------------------------------------------------------------------------
# Simulator class
# ---------------------------------------------------------------------------
class kMC_simulator:
    def __init__(self, cM0, cI0, cRAFT0, V_MC, maxlen, logtime, ReactionTime,
                 ReactionTemp, cS0=0.0, params=None, seed=None, verbose=False):
        p = dict(DEFAULT_PARAMS)
        if params is not None:
            p.update(params)
        self.params = p
        self.verbose = verbose
        if seed is not None:
            seed_numba(int(seed))

        self.Temp = ReactionTemp
        self.ReactionTime = ReactionTime
        self.N_A = N_A
        self.cM0, self.cI0, self.cRAFT0, self.cS0 = cM0, cI0, cRAFT0, cS0
        self.V_MC = V_MC
        self.maxlen = maxlen
        self.logtime = logtime
        T = self.Temp

        # macroscopic rate coefficients (L, mol, s)
        self.kd = 2.89E15 * np.exp(-130230 / (R_GAS * T))
        self.ki = 1680.
        self.kp = (10 ** 6.427) * np.exp(-22360 / (R_GAS * T))
        self.kt = p['kt_A'] * np.exp(-p['kt_EaR'] / T)
        self.ktc = p['frac_comb'] * self.kt
        self.ktd = (1. - p['frac_comb']) * self.kt
        self.ktrM = p['CM'] * self.kp
        self.ktrS = p['CS'] * self.kp
        self.ktrS_deg = p['CS_deg'] * self.kp
        self.kadd = 2. * p['Ctr_main'] * self.kp
        self.kfrag = p['kfrag']
        self.kadd0 = p['kadd0_rel'] * self.kadd
        self.kfrag0_P = p['kfrag0_P']
        self.kfrag0_R = p['kfrag0_R']
        self.kaddR = self.kadd if p['kaddR'] is None else p['kaddR']
        self.kreinit = self.ki if p['kreinit'] is None else p['kreinit']

        VN = self.V_MC * self.N_A
        k = np.zeros(N_K)
        k[K_D] = self.kd
        k[K_I] = self.ki / VN
        k[K_P] = self.kp / VN
        k[K_TC] = self.ktc / VN
        k[K_TD] = self.ktd / VN
        k[K_TRM] = self.ktrM / VN
        k[K_TRS] = self.ktrS / VN
        k[K_ADD0] = self.kadd0 / VN
        k[K_FRAG0P] = self.kfrag0_P
        k[K_FRAG0R] = self.kfrag0_R
        k[K_ADDR] = self.kaddR / VN
        k[K_REINIT] = self.kreinit / VN
        k[K_ADD] = self.kadd / VN
        k[K_FRAG] = self.kfrag
        k[F_EFF] = p['f']
        k[K_TRSDEG] = self.ktrS_deg / VN
        self.k_MC = k

    def get_scale(self, nI):
        cI = nI / (self.V_MC * self.N_A)
        Vmin = 2 / (self.N_A * (self.params['f'] * self.kd * cI / (self.ktc + self.ktd)) ** 0.5)
        return self.V_MC / Vmin

    def _dormant_distribution(self, macroRAFT, int0, intA, n):
        """Dormant chains incl. arms held in intermediate radicals."""
        dorm = macroRAFT.astype(float)
        if n[NINT0_] > 0:
            dorm += np.bincount(int0[:n[NINT0_]], minlength=self.maxlen)
        if n[NINT_] > 0:
            dorm += np.bincount(intA[:n[NINT_]].ravel(), minlength=self.maxlen)
        return dorm

    def Run_simulation(self):
        VN = self.V_MC * self.N_A
        n = np.zeros(N_STATE, dtype=np.int64)
        n[I_] = int(self.cI0 * VN)
        n[M_] = int(self.cM0 * VN)
        n[S_] = int(self.cS0 * VN)
        n[RAFT0_] = int(self.cRAFT0 * VN)
        nM0 = n[M_]
        self.nS0, self.nRAFT0 = n[S_], n[RAFT0_]

        macroP = np.zeros(self.maxlen, dtype=np.int64)
        macroD = np.zeros(self.maxlen, dtype=np.int64)
        macroRAFT = np.zeros(self.maxlen, dtype=np.int64)
        int0 = np.zeros(1024, dtype=np.int64)
        intA = np.zeros((1024, 2), dtype=np.int64)
        counter = np.zeros(N_RXN, dtype=np.int64)

        with_scaling = 1
        scale_factor = self.get_scale(n[I_])
        if scale_factor > 1:
            with_scaling = 0
            scale_factor = 1
            if self.verbose:
                print('Warning - Scale factor is larger than 1. Turning off scaling option')

        time = 0.0
        nextlogtime = self.logtime
        t_samples, X_samples, Mn_samples, Liv_samples, Dist_samples = [], [], [], [], []
        Raft0_samples, Nch_samples = [], []

        def output():
            self.state = dict(n=n, macroP=macroP, macroD=macroD, macroRAFT=macroRAFT,
                              int0=int0[:n[NINT0_]], intA=intA[:n[NINT_]],
                              counter=dict(zip(REACTION_NAMES, counter)), nM0=nM0,
                              scale=scale_factor, time=time)
            self.n_chains = np.array(Nch_samples, dtype=float)
            if len(t_samples) == 0:
                return (np.zeros(0), np.zeros(0), np.zeros(0),
                        np.zeros((0, self.maxlen)), np.zeros(0), np.zeros(0))
            return (np.array(t_samples), np.array(X_samples), np.array(Mn_samples),
                    np.array(Dist_samples), np.array(Liv_samples),
                    np.array(Raft0_samples, dtype=float))

        def log_sample():
            """Append the current state; returns X (or None if no chains yet)."""
            X = 1 - n[M_] / nM0
            dorm = self._dormant_distribution(macroRAFT, int0, intA, n)
            chains = macroD + dorm
            nchains = chains.sum()
            if nchains == 0:
                return None
            Mn = np.sum(np.arange(1, 1 + self.maxlen) * chains) / nchains
            t_samples.append(time)
            X_samples.append(X)
            Mn_samples.append(Mn)
            Liv_samples.append(dorm.sum() / nchains)
            Dist_samples.append(chains / nchains)
            Raft0_samples.append(n[RAFT0_])     # unreacted initial RAFT agent
            Nch_samples.append(nchains)
            return X

        while True:
            t_stop = min(nextlogtime, self.ReactionTime)
            time, status = kmc_run(n, self.k_MC, macroP, macroD, macroRAFT,
                                   int0, intA, counter, time, t_stop, scale_factor, 2000)
            if status == 2:     # grow intermediate storage
                if n[NINT0_] >= int0.shape[0]:
                    int0 = np.concatenate((int0, np.zeros_like(int0)))
                if n[NINT_] >= intA.shape[0]:
                    intA = np.concatenate((intA, np.zeros_like(intA)))
                continue
            if status == 1 or status == 4:
                log_sample()    # keep the state at the early stop
                return output()
            if with_scaling == 1:
                scale_factor = self.get_scale(n[I_])
            if time >= self.ReactionTime:
                log_sample()    # log the final time point
                return output()
            if status == 0:     # log
                nextlogtime = time + self.logtime
                X = log_sample()
                if X is not None and X > 0.98:
                    return output()
