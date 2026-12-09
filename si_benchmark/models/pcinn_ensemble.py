"""PCINN (lambda = 0.1) and plain NN (lambda = 0) ensembles.

The network, normalization, Jacobians, training loop and leave-one-out ensemble mirror
the paper code. Differences:
- the kinetic parameter dict `p` (after the refit) is passed in, not read from globals;
- each ensemble member gets its own torch seed (reproducible and safe across processes);
- with lambda = 0 the derivative term is skipped (it is multiplied by 0, so the result is
  identical) and so is the refit (it then only feeds the normalization of the unmeasured
  living-fraction output).
Fixed settings: 2 x 64 tanh, Adam 1e-3, 1200 epochs, 32 domain points, lambda 0.1.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.func import vmap, jacrev

from models import model_constants as C
from common.design_space import compute_F, compute_rate
from models.kinetic_model import raft_model_batch, bo_to_model_inputs, recalibrate

N_EPOCHS = 1200
LEARNING_RATE = 0.001
LAMBDA_DERIV = 0.1
N_DOMAIN_SAMPLES = 32
HIDDEN_LAYERS = [64, 64]


class RAFTNet(nn.Module):
    def __init__(self, hidden_layers, n_outputs):
        super().__init__()
        layers, in_size = [], 5
        for h in hidden_layers:
            layers += [nn.Linear(in_size, h), nn.Tanh()]
            in_size = h
        layers.append(nn.Linear(in_size, n_outputs))
        self.network = nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.network(x)


def compute_normalization_params(inputs, outputs):
    input_min, input_max = inputs.min(dim=0)[0], inputs.max(dim=0)[0]
    output_min, output_max = outputs.min(dim=0)[0], outputs.max(dim=0)[0]
    for mn, mx in [(input_min, input_max), (output_min, output_max)]:
        rng = mx - mn
        eps = torch.maximum(rng * 0.01, torch.ones_like(rng) * 0.01)
        mx[:] = torch.where(rng < 1e-6, mn + eps, mx)
    return {'input_min': input_min, 'input_max': input_max,
            'output_min': output_min, 'output_max': output_max}


def normalize(d, lo, hi):
    return (d - lo) / (hi - lo)


def denormalize(d, lo, hi):
    return d * (hi - lo) + lo


def compute_model_jacobian_vmap(model, inputs_norm):
    def f(x):
        return model(x.unsqueeze(0)).squeeze(0)
    return vmap(jacrev(f))(inputs_norm)


def compute_theory_jacobian(inputs_norm, norm_params, p):
    inputs = denormalize(inputs_norm, norm_params['input_min'], norm_params['input_max'])
    inputs_grad = inputs.clone().detach().requires_grad_(True)
    full = raft_model_batch(inputs_grad, p)
    B, n_active = inputs.shape[0], len(C.ACTIVE_INDICES)
    jac = torch.zeros(B, n_active, 5)
    for i, out_idx in enumerate(C.ACTIVE_INDICES):
        for j in range(5):
            retain = not (i == n_active - 1 and j == 4)
            g = torch.autograd.grad(full[:, out_idx].sum(), inputs_grad,
                                    retain_graph=retain, create_graph=False)[0]
            jac[:, i, j] = g[:, j]
    for i in range(n_active):
        for j in range(5):
            jac[:, i, j] *= ((norm_params['input_max'][j] - norm_params['input_min'][j]) /
                             (norm_params['output_max'][i] - norm_params['output_min'][i]))
    return jac


def train_pcinn(model, train_inputs, train_outputs_active, norm_params, p,
                pdi_valid_mask=None, n_epochs=N_EPOCHS, lr=LEARNING_RATE,
                lambda_deriv=LAMBDA_DERIV, n_domain_samples=N_DOMAIN_SAMPLES):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    in_norm = normalize(train_inputs, norm_params['input_min'], norm_params['input_max'])
    out_norm = normalize(train_outputs_active, norm_params['output_min'], norm_params['output_max'])
    out_norm_measured = out_norm[:, C.MEASURED_INDICES]
    w = torch.ones(train_inputs.shape[0], len(C.MEASURED_INDICES))
    if pdi_valid_mask is not None:
        w[~pdi_valid_mask, C.PDI_MEASURED_IDX] = 0.0
    for _ in range(n_epochs):
        model.train()
        optimizer.zero_grad()
        pred = model(in_norm)[:, C.MEASURED_INDICES]
        loss = ((pred - out_norm_measured) ** 2 * w).sum() / w.sum()
        if lambda_deriv > 0:
            dom = torch.rand(n_domain_samples, 5).requires_grad_(True)
            mj = compute_model_jacobian_vmap(model, dom)
            tj = compute_theory_jacobian(dom, norm_params, p)
            tj = torch.nan_to_num(tj, nan=0.0, posinf=50.0, neginf=-50.0)
            tj = torch.clamp(tj, min=-50.0, max=50.0)
            loss = loss + lambda_deriv * nn.MSELoss()(mj, tj)
        loss.backward()
        optimizer.step()
    model.eval()
    return model


def loo_folds(n):
    """Leave-one-out: n folds with one held-out point each."""
    return [np.array([i]) for i in range(n)]


class NetEnsemble:
    """PCINN (lam = 0.1) or NN (lam = 0). One leave-one-out member per training point."""

    def __init__(self, lam=LAMBDA_DERIV, seed=0, n_epochs=N_EPOCHS):
        self.lam, self.seed, self.n_epochs = lam, seed, n_epochs
        self.members, self.p, self.refit_info = [], None, None

    def fit(self, tau_min, R1, R2, X, Mn, D):
        X = np.asarray(X, float)
        n = len(X)
        if self.lam > 0:
            self.p, self.refit_info = recalibrate(tau_min, R1, R2, X, Mn, D)
        else:
            self.p, self.refit_info = C.base_params(), None
        inputs = bo_to_model_inputs(tau_min, R1, R2)
        out = torch.full((n, 4), float('nan'))
        out[:, 0] = torch.tensor(X, dtype=torch.float32)
        out[:, 1] = torch.tensor(np.asarray(Mn, float), dtype=torch.float32)
        out[:, 2] = torch.tensor(np.asarray(D, float), dtype=torch.float32)
        out = out[:, C.ACTIVE_INDICES]
        self.members = []
        for k, test in enumerate(loo_folds(n)):
            mask = np.ones(n, bool)
            mask[test] = False
            tin, tout = inputs[mask], out[mask].clone()
            nan = torch.isnan(tout)
            if nan.any():
                with torch.no_grad():
                    th = raft_model_batch(tin, self.p)[:, C.ACTIVE_INDICES]
                tout[nan] = th[nan]
            norm = compute_normalization_params(tin, tout)
            pdi_mask = torch.tensor(X[mask] >= C.PDI_VALID_MIN_X)
            torch.manual_seed(int(self.seed) * 10007 + k)
            model = RAFTNet(HIDDEN_LAYERS, C.N_OUTPUTS_PCINN)
            train_pcinn(model, tin, tout, norm, self.p, pdi_valid_mask=pdi_mask,
                        n_epochs=self.n_epochs, lambda_deriv=self.lam)
            self.members.append((model, norm))
        return self

    def predict_members(self, tau_min, R1, R2):
        """Per-member predictions, arrays of shape (members, points)."""
        inputs = bo_to_model_inputs(tau_min, R1, R2)
        ix = {name: i for i, name in enumerate(C.ACTIVE_OUTPUT_NAMES)}
        Xs, Mns, Ds = [], [], []
        for model, pn in self.members:
            with torch.no_grad():
                pr = denormalize(model(normalize(inputs, pn['input_min'], pn['input_max'])),
                                 pn['output_min'], pn['output_max']).numpy()
            pr = np.nan_to_num(pr, nan=0.0)
            Xs.append(np.clip(pr[:, ix['X']], 0.0, 1.0))
            Mns.append(np.maximum(pr[:, ix['Mn']], 0.0))
            Ds.append(np.maximum(pr[:, ix['PDI']], 1.0))
        Xs, Mns, Ds = np.array(Xs), np.array(Mns), np.array(Ds)
        return dict(X=Xs, Mn=Mns, D=Ds, F=compute_F(Mns, Ds),
                    Rate=compute_rate(Xs, np.asarray(R2, float)[None], np.asarray(tau_min, float)[None]))

    def predict(self, tau_min, R1, R2):
        """Point = ensemble mean (F and Rate from the mean X, Mn, D).
        Intervals: mean +/- 1 and 2 standard deviations over the members."""
        m = self.predict_members(tau_min, R1, R2)
        res = {k: m[k].mean(0) for k in ('X', 'Mn', 'D')}
        res['F'] = compute_F(res['Mn'], res['D'])
        res['Rate'] = compute_rate(res['X'], R2, tau_min)
        for k in ('X', 'Mn', 'D', 'F', 'Rate'):
            sd = m[k].std(0)
            res[k + '_sd'] = sd
            for z in (1, 2):
                res[f'{k}_lo{z}'] = res[k] - z * sd
                res[f'{k}_hi{z}'] = res[k] + z * sd
        return res

    def thompson(self, tau_min, R1, R2, S, rng=None):
        """One Thompson sample per member (S must equal the number of members)."""
        m = self.predict_members(tau_min, R1, R2)
        assert m['F'].shape[0] == S, (m['F'].shape, S)
        return m['F'], m['Rate']
