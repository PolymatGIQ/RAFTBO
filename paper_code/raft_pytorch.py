"""
RAFT Polymerization Model in PyTorch

This module implements the analytical RAFT kinetic model using PyTorch,
enabling automatic differentiation for physics-informed neural networks.

Rate constants and physical parameters are imported from config.py.

Inputs: [M]₀, [R]₀, [I]₀, T, t
Outputs: X (conversion), Mn, PDI, LF

Date: 2026-03-05
"""

import torch
from config import MW_MONOMER, MW_RAFT, F_INITIATOR, F_COUPLING, calculate_rate_constants


# ============================================================================
# ANALYTICAL RAFT MODEL
# ============================================================================
def raft_model_torch(M0, R0, I0, T, t, perturbed=False, rate_constants=None, f_fc=None):
    """
    Compute RAFT polymerization outputs using PyTorch.
    Fully differentiable with respect to all inputs.

    Parameters
    ----------
    M0 : torch.Tensor
        Initial monomer concentration [mol/L]
    R0 : torch.Tensor
        Initial RAFT agent concentration [mol/L]
    I0 : torch.Tensor
        Initial initiator concentration [mol/L]
    T : torch.Tensor
        Temperature [°C]
    t : torch.Tensor
        Time [s]
    perturbed : bool
        If True, use perturbed rate constants (ignored if rate_constants is provided).
    rate_constants : dict or None
        If provided, use these rate constants instead of computing from config.
        Expected keys: 'kp', 'kt', 'kr', 'kd' (torch tensors).
        This allows external callers (e.g., calibrate.py) to inject learnable
        rate constants while reusing the same kinetic equations.
    f_fc : tuple of (torch.Tensor, torch.Tensor) or None
        If provided, use these values for (f, fc) instead of config defaults.
        Allows calibrate.py to optimize initiator efficiency and coupling fraction.

    Returns
    -------
    tuple of torch.Tensor
        (X, Mn, PDI, LF)
    """

    if rate_constants is not None:
        rc = rate_constants
    else:
        rc = calculate_rate_constants(T, perturbed=perturbed)

    kp = rc['kp']
    kt = rc['kt']
    kr = rc['kr']
    kd = rc['kd']

    if f_fc is not None:
        f, fc = f_fc
    else:
        f = F_INITIATOR
        fc = F_COUPLING

    MW = MW_MONOMER

    # =====================================================================
    # CONVERSION (X)
    # =====================================================================
    # Pseudo-first-order integrated rate law with AIBN decomposition:
    # X = 1 - exp( -2α/kd * (1 - exp(-kd*t/2)) )
    # where α = kp * sqrt(2*f*kd*[I]₀ / kt)
    alpha = kp * torch.sqrt(2 * f * kd * I0 / kt)
    X = 1 - torch.exp(-2 * alpha / kd * (1 - torch.exp(-kd * t / 2)))
    X_safe = torch.clamp(X, min=1e-6)

    # =====================================================================
    # TOTAL POLYMER CHAINS & NUMBER-AVERAGE QUANTITIES
    # =====================================================================
    # Each AIBN gives 2 radicals; with efficiency f: 2f*I0*(1-exp(-kd*t)) initiated chains
    # Combination merges 2 chains → 1, reducing count by factor (1 - fc/2)
    chains_from_I = 2 * f * I0 * (1 - torch.exp(-kd * t)) * (1 - fc / 2)
    total_chains = R0 + chains_from_I

    # Number-average degree of polymerization
    xn = (X * M0) / (total_chains + 1e-10)

    # Number-average molecular weight (includes RAFT end-group mass)
    Mn = xn * MW + MW_RAFT

    # =====================================================================
    # LIVING CHAIN FRACTION (LF)
    # =====================================================================
    LF = R0 / total_chains

    # =====================================================================
    # DISPERSITY (Đ) - Four-term RAFT equation
    # =====================================================================
    """
    Đ = T1 + T2 + T3 + T4
    
    Based on the blend-and-block strategy adapted for RAFT polymerization.
    The overall polymer population is treated as a BLEND of subpopulations dead chains terminated at different times,
    where each subpopulation is a BLOCK polymer of segments grown in successive transfer cycles.

    Ref: Wilding et al., Macromolecules 2023, 56, 1581–1591, Eq. 8.
    Foundation: Mastan & Zhu, Macromolecules 2015, 48, 6440–6449.
    Ideal limit: Harrisson, Polymers 2018, 10, 887, Eq. 24.
    """

    # ---- Term 1 (T1): Baseline ----
    T1 = 1.0  # The minimum possible dispersity. A perfectly uniform sample has Đ = 1.

    # ---- Term 2 (T2): Poisson broadening (1/xn) ----
    """
    From the statistical nature of chain growth: even in a perfect living polymerization (all chains initiated simultaneously, no termination),
    the random addition of monomers produces a Poisson distribution with Đ = 1 + 1/DPn. This term vanishes for long chains.
    Ref: Flory, J. Am. Chem. Soc. 1940, 62, 1561 (Poisson distribution).
    Equivalent to [CTA]₀/[M]₀ in Wilding et al. notation (= R0 / (X*M0)).
    """

    xn_safe = torch.clamp(xn, min=1.0)
    T2 = 1.0 / xn_safe

    # ---- Term 3 (T3): RAFT transfer broadening ----
    """
    In RDRP, chains are not continuously active, they undergo cycles of activation (propagation) and deactivation (transfer to RAFT agent).
    During each active period, multiple monomers may add before the chain is deactivated.
    The number of monomers added per cycle is governed by kp/ktr: higher ktr (faster transfer) means fewer monomers per cycle,
    giving narrower distributions. This is the dominant source of broadening beyond Poisson in well-controlled RAFT.

    In RAFT, the chain transfer constant Ctr = ktr/kp, and the "deactivating agent" and "dormant polymer" are the same species ([S*] = [PS]), so
    CS = kd[S*]/(kp[PS]) = ktr/kp = Ctr.
    Ref: Müller et al., Macromolecules 1995, 28, 4326 (original derivation);
         Harrisson, Polymers 2018, Eq. 24 (rederived via CLD approach).

    T3 = (1/Ctr) * (2 - X) / X  =  (kp/ktr) * (2/X - 1)

    Note: kr in our config is the effective transfer rate constant (ktr),
    consistent with the Mayo-type treatment where kr = kadd * kfrag/(kfrag+kadd).
    """

    T3 = (kp / kr) * (2.0 / X_safe - 1.0)

    # ---- Term 4 (T4): Dead-chain broadening ----
    """
    Radical termination produces dead chains that stop growing while living chains continue.
    This creates a bimodal-like broadening that INCREASES with conversion (unlike T3 which decreases).
    T4 explains the commonly observed PDI minimum followed by an upturn at high conversion.

    Derived via blend-and-block theory: the dead chains formed at different times constitute subpopulations with different average chain lengths.
    Blending these subpopulations with the remaining living chains broadens the overall distribution.
    Ref: Wilding et al., Macromolecules 2023, 56, 1581–1591, Eqs. 5 & 7.

    T4 ≈  2 * kt * [Pr]² * (-ln(1-X)) / (kp * [CTA]₀ * X²)     (Eq. 5)

    where [Pr] is the quasi-steady-state radical concentration.
    Under QSSA with degenerative RAFT equilibrium (ktr = k-tr):
      d[Pr]/dt = rI - kt[Pr]² ≈ 0   →   [Pr] = sqrt(rI / kt)
    The rate of initiation for AIBN at time t is:
      rI = 2 * f * kd * [I]₀ * exp(-kd*t)

    For our analytical model we use the time-averaged radical concentration consistent with the pseudo-first-order kinetics assumption:
      [Pr] = sqrt(2 * f * kd * I0 / kt)
    This is the same steady-state [Pr] used in the conversion derivation.

    Technical note: Wilding et al. used Gaussian quadrature with one node to evaluate the double integral from blend-and-block theory,
    yielding α/4 in the Taylor expansion. Analytical integration gives α/3 instead, but the Gaussian quadrature version was shown to match experiments better.
    (Wang et al., ACS Macro Lett. 2023, 12, 1423–1436)
    """

    # Steady-state radical concentration [mol/L]
    Pr = torch.sqrt(2.0 * f * kd * I0 / kt)

    # -ln(1-X): this is the integrated "kinetic time" that appears when
    # converting the time integral to a conversion integral via t = -ln(1-X)/(kp*[Pr])
    neg_ln_1mX = -torch.log(1.0 - X_safe)

    # Dead-chain broadening term
    # T4 = 2 * kt * [Pr]² * (-ln(1-X)) / (kp * [CTA]₀ * X²), Since [Pr]² = 2*f*kd*I0/kt, this simplifies to:
    # T4 = 2 * (2*f*kd*I0) * (-ln(1-X)) / (kp * R0 * X²) = 4*f*kd*I0 * (-ln(1-X)) / (kp * R0 * X²)
    # We keep the unsimplified form for clarity and numerical consistency.
    T4 = 2.0 * kt * Pr**2 * neg_ln_1mX / (kp * R0 * X_safe**2)

    # ---- Combine all four terms ----
    PDI_raw = T1 + T2 + T3 + T4

    # Physical bounds (safety net only - should rarely activate with properly calibrated rate constants)
    # Lower bound: Đ ≥ 1.0 by definition (Mw ≥ Mn always)
    # Upper bound: Đ ≤ 2.5 (well beyond uncontrolled FRP limit of ~2.0 for disproportionation; allows for combination broadening)
    PDI = torch.clamp(PDI_raw, min=1.0, max=2.5)

    return X, Mn, PDI, LF


# ============================================================================
# BATCH PROCESSING
# ============================================================================
def raft_model_batch(inputs, perturbed=False, rate_constants=None, f_fc=None):
    """
    Process a batch of inputs through the RAFT model.

    Parameters
    ----------
    inputs : torch.Tensor
        Shape (batch_size, 5) or (5,).
        Columns: [M0, R0, I0, T_celsius, t]
    perturbed : bool
        If True, use perturbed rate constants.
    rate_constants : dict or None
        If provided, use these rate constants.
    f_fc : tuple or None
        If provided, (f, fc) to override config defaults.

    Returns
    -------
    torch.Tensor
        Shape (batch_size, 4) or (4,).
        Columns: [X, Mn, PDI, LF]
    """
    single_sample = (inputs.dim() == 1)
    if single_sample:
        inputs = inputs.unsqueeze(0)

    M0 = inputs[:, 0]
    R0 = inputs[:, 1]
    I0 = inputs[:, 2]
    T_celsius = inputs[:, 3]
    t = inputs[:, 4]

    X, Mn, PDI, LF = raft_model_torch(M0, R0, I0, T_celsius, t, perturbed=perturbed, rate_constants=rate_constants, f_fc=f_fc)

    outputs = torch.stack([X, Mn, PDI, LF], dim=1)

    if single_sample:
        outputs = outputs.squeeze(0)

    return outputs


# ============================================================================
# JACOBIAN COMPUTATION
# ============================================================================
def compute_jacobian(inputs, perturbed=False):
    """
    Compute the Jacobian matrix for a single sample.
    Jacobian[i, j] = ∂(output_i) / ∂(input_j)

    Parameters
    ----------
    inputs : torch.Tensor
        Shape (5,) - single sample [M0, R0, I0, T_celsius, t]
    perturbed : bool
        If True, use perturbed rate constants.

    Returns
    -------
    torch.Tensor
        Jacobian matrix of shape (4, 5)
    """
    inputs = inputs.clone().detach().requires_grad_(True)
    outputs = raft_model_batch(inputs, perturbed=perturbed)

    jacobian = torch.zeros(4, 5)
    for i in range(4):
        grad = torch.autograd.grad(outputs[i], inputs, retain_graph=(i < 3), create_graph=False)[0]
        jacobian[i, :] = grad

    return jacobian


def compute_jacobian_batch(inputs_batch, perturbed=False):
    """
    Compute Jacobian matrices for a batch of inputs.

    Parameters
    ----------
    inputs_batch : torch.Tensor
        Shape (batch_size, 5)
    perturbed : bool
        If True, use perturbed rate constants.

    Returns
    -------
    torch.Tensor
        Shape (batch_size, 4, 5)
    """
    batch_size = inputs_batch.shape[0]
    jacobians = torch.zeros(batch_size, 4, 5)

    for i in range(batch_size):
        jacobians[i] = compute_jacobian(inputs_batch[i], perturbed=perturbed)

    return jacobians


def compute_jacobian_vmap(inputs_batch, perturbed=False):
    """
    Compute Jacobian matrices for a batch using vectorization.

    Parameters
    ----------
    inputs_batch : torch.Tensor
        Shape (batch_size, 5)
    perturbed : bool
        If True, use perturbed rate constants.

    Returns
    -------
    torch.Tensor
        Shape (batch_size, 4, 5)
    """
    inputs_batch = inputs_batch.clone().detach().requires_grad_(True)
    outputs_batch = raft_model_batch(inputs_batch, perturbed=perturbed)

    jacobians = torch.zeros(inputs_batch.shape[0], 4, 5)

    for i in range(4):
        for j in range(5):
            grad = torch.autograd.grad(outputs_batch[:, i].sum(), inputs_batch, retain_graph=True, create_graph=False)[0]
            jacobians[:, i, j] = grad[:, j]

    return jacobians


# ============================================================================
# Main
# ============================================================================
if __name__ == "__main__":
    print("\nRAFT model is running successfully!")