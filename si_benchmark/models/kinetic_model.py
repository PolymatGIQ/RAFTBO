"""Analytical RAFT kinetic model and its refit.

The equations and the refit mirror the paper code. The only difference is that the
constants are passed in as a parameter dict `p` (see model_constants.base_params)
instead of module globals, so a refit returns a new dict.
"""
import numpy as np
import torch
import torch.nn as nn

from models import model_constants as C
from common.design_space import RAFT0, TEMP


# ---------------------------------------------------------------------------
# Analytical model
# ---------------------------------------------------------------------------
def raft_model_torch(M0, R0, I0, T, t, p):
    rc = C.rate_constants(T, p)
    return model_core(M0, R0, I0, t, rc['kp'], rc['kt'], rc['kr'], rc['kd'], p['f'], p['fc'], p)


def model_core(M0, R0, I0, t, kp, kt, kr, kd, f, fc, p):
    """Closed-form X, Mn, dispersity (PDI) and living fraction (LF)."""
    MW = p['MW_MONOMER']

    # Conversion: pseudo-first-order with AIBN decay
    alpha = kp * torch.sqrt(2 * f * kd * I0 / kt)
    X = 1 - torch.exp(-2 * alpha / kd * (1 - torch.exp(-kd * t / 2)))
    X_safe = torch.clamp(X, min=1e-6)

    # Chains and Mn
    chains_from_I = 2 * f * I0 * (1 - torch.exp(-kd * t)) * (1 - fc / 2)
    total_chains = R0 + chains_from_I
    xn = (X * M0) / (total_chains + 1e-10)
    Mn = xn * MW + p['MW_RAFT']

    # Living fraction
    LF = R0 / total_chains

    # Dispersity: four-term RAFT equation (Wilding et al. 2023, Eq. 8)
    T1 = 1.0
    xn_safe = torch.clamp(xn, min=1.0)
    T2 = 1.0 / xn_safe
    T3 = (kp / kr) * (2.0 / X_safe - 1.0)
    Pr = torch.sqrt(2.0 * f * kd * I0 / kt)
    neg_ln_1mX = -torch.log(1.0 - X_safe)
    T4 = 2.0 * kt * Pr ** 2 * neg_ln_1mX / (kp * R0 * X_safe ** 2)
    PDI = torch.clamp(T1 + T2 + T3 + T4, min=1.0, max=2.5)
    return X, Mn, PDI, LF


def raft_model_batch(inputs, p):
    """inputs (N, 5) = [M0, R0, I0, T_C, t_s] -> (N, 4) = [X, Mn, PDI, LF]."""
    single = inputs.dim() == 1
    if single:
        inputs = inputs.unsqueeze(0)
    out = torch.stack(raft_model_torch(inputs[:, 0], inputs[:, 1], inputs[:, 2],
                                       inputs[:, 3], inputs[:, 4], p), dim=1)
    return out.squeeze(0) if single else out


def bo_to_model_inputs(tau_min, R1, R2, dtype=torch.float32):
    """(tau_min, R1, R2) -> model inputs [M0, R0, I0, T, t]."""
    tau_min = np.asarray(tau_min, dtype=np.float64)
    R1 = np.asarray(R1, dtype=np.float64)
    R2 = np.asarray(R2, dtype=np.float64)
    M0 = R2 * RAFT0
    inp = np.column_stack([M0, np.full_like(M0, RAFT0), RAFT0 / R1,
                           np.full_like(M0, TEMP), tau_min * 60.0])
    return torch.tensor(inp, dtype=dtype)


# ---------------------------------------------------------------------------
# Refit of omega, Ctr, f, fc
# ---------------------------------------------------------------------------
class RAFTCalibrationModel(nn.Module):
    """kp, kd fixed. Learn ln A_omega, ln A_Ctr, f, fc (Ea fixed: one temperature)."""

    def __init__(self, p0):
        super().__init__()
        self.p0 = dict(p0)
        A_omega = p0['AP_KP'] / np.sqrt(p0['AP_KT'])
        A_ctr = p0['AP_KR'] / p0['AP_KP']
        self.ln_A_omega = nn.Parameter(torch.tensor(np.log(A_omega), dtype=torch.float64))
        self.ln_A_Ctr = nn.Parameter(torch.tensor(np.log(A_ctr), dtype=torch.float64))
        self.register_buffer('Ea_omega', torch.tensor(p0['EA_KP'] - 0.5 * p0['EA_KT'], dtype=torch.float64))
        self.register_buffer('Ea_Ctr', torch.tensor(p0['EA_KR'] - p0['EA_KP'], dtype=torch.float64))
        f0, fc0 = p0['f'], p0['fc']
        self.raw_f = nn.Parameter(torch.tensor(np.log((f0 - C.F_LO) / (C.F_HI - f0)), dtype=torch.float64))
        self.raw_fc = nn.Parameter(torch.tensor(np.log((fc0 - C.FC_LO) / (C.FC_HI - fc0)), dtype=torch.float64))

    def get_f_fc(self):
        f = C.F_LO + (C.F_HI - C.F_LO) * torch.sigmoid(self.raw_f)
        fc = C.FC_LO + (C.FC_HI - C.FC_LO) * torch.sigmoid(self.raw_fc)
        return f, fc

    def rate_constants(self, T_celsius):
        p = self.p0
        T = T_celsius.double() + 273.15
        kp = p['AP_KP'] * torch.exp(-p['EA_KP'] / (C.R_GAS * T))
        kd = p['AP_KD'] * torch.exp(-p['EA_KD'] / (C.R_GAS * T))
        omega = torch.exp(self.ln_A_omega) * torch.exp(-self.Ea_omega / (C.R_GAS * T))
        omega = torch.clamp(omega, min=C.OMEGA_BOUNDS[0], max=C.OMEGA_BOUNDS[1])
        Ctr = torch.exp(self.ln_A_Ctr) * torch.exp(-self.Ea_Ctr / (C.R_GAS * T))
        Ctr = torch.clamp(Ctr, min=C.CTR_BOUNDS[0], max=C.CTR_BOUNDS[1])
        return kp, (kp / omega) ** 2, Ctr * kp, kd

    def forward(self, inputs):
        kp, kt, kr, kd = self.rate_constants(inputs[:, 3])
        f, fc = self.get_f_fc()
        X, Mn, PDI, _ = model_core(inputs[:, 0], inputs[:, 1], inputs[:, 2], inputs[:, 4],
                                   kp, kt, kr, kd, f, fc, self.p0)
        return torch.stack([X, Mn, PDI], dim=1)


def _calib_loss(pred, targets, pdi_mask, scale):
    r = (pred - targets) / scale
    loss = C.W_X * (r[:, 0] ** 2).mean() + C.W_MN * (r[:, 1] ** 2).mean()
    if pdi_mask.any():
        loss = loss + C.W_PDI * (r[pdi_mask, 2] ** 2).mean()
    return loss


def recalibrate(tau_min, R1, R2, X, Mn, D, p0=None, n_iters=C.CALIB_ITERS, lr=C.CALIB_LR):
    """Refit omega, Ctr, f, fc on the data. Dispersity data with X < PDI_VALID_MIN_X are left out.

    Returns (parameter dict for raft_model_torch, info dict).
    """
    p0 = C.base_params() if p0 is None else p0
    inputs = bo_to_model_inputs(tau_min, R1, R2, dtype=torch.float64)
    targets = torch.tensor(np.column_stack([X, Mn, D]), dtype=torch.float64)
    pdi_mask = targets[:, 0] >= C.PDI_VALID_MIN_X
    scale = torch.tensor([max(targets[:, 0].max().item(), 0.01),
                          max(targets[:, 1].max().item(), 1.0),
                          max(targets[:, 2].max().item() - 1.0, 0.01)], dtype=torch.float64)

    model = RAFTCalibrationModel(p0)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5,
                                                       patience=500, min_lr=1e-6)
    for _ in range(n_iters):
        opt.zero_grad()
        loss = _calib_loss(model(inputs), targets, pdi_mask, scale)
        loss.backward()
        opt.step()
        sched.step(loss.item())

    with torch.no_grad():
        Tm = torch.tensor(TEMP, dtype=torch.float64)
        kp, kt, kr, _ = model.rate_constants(Tm)
        f, fc = model.get_f_fc()
        final = _calib_loss(model(inputs), targets, pdi_mask, scale).item()
    # New AP_KT and AP_KR from the values at 90 C, Ea unchanged
    TK = TEMP + 273.15
    p = dict(p0)
    p['AP_KT'] = kt.item() / np.exp(-p0['EA_KT'] / (C.R_GAS * TK))
    p['AP_KR'] = kr.item() / np.exp(-p0['EA_KR'] / (C.R_GAS * TK))
    p['f'], p['fc'] = f.item(), fc.item()
    info = dict(omega=kp.item() / np.sqrt(kt.item()), Ctr=kr.item() / kp.item(),
                f=p['f'], fc=p['fc'], loss=final)
    return p, info
