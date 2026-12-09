"""Gaussian process surrogates and the refitted analytical model.

GP-obj: two GPs on log F and log Rate.
GP-out: three GPs on logit X, log Mn and log(D - 1); F and Rate are computed from them.
Analytical: the analytical kinetic model after the refit (no uncertainty). Study A only.

All GPs: Matern 5/2 kernel with one length scale per input (ARD), constant scale,
white-noise term, normalize_y, 5 optimizer restarts, random_state 42, inputs
log-normalized to the unit box. Uncertainty and Thompson samples use the latent
(noise-free) posterior.
"""
import warnings
import numpy as np
import torch
from scipy.linalg import solve_triangular
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from common.design_space import to_unit, compute_F, compute_rate
from models.kinetic_model import recalibrate, raft_model_batch, bo_to_model_inputs

warnings.filterwarnings('ignore', category=ConvergenceWarning)
EPS = 1e-6
Q1 = (15.865, 84.135)       # +/- 1 sigma probability content
Q2 = (2.275, 97.725)        # +/- 2 sigma
N_MARGINAL = 2000           # marginal samples for intervals


def make_gp():
    kernel = ConstantKernel(1.0) * Matern(length_scale=[1.0, 1.0, 1.0], nu=2.5) \
        + WhiteKernel(noise_level=1e-4)
    return GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5,
                                    random_state=42, normalize_y=True)


def latent_posterior(gp, U, full_cov=False):
    """Mean and (co)variance of the latent function (white noise removed), in y units."""
    signal = gp.kernel_.k1
    Ks = signal(U, gp.X_train_)
    mean = Ks @ gp.alpha_
    v = solve_triangular(gp.L_, Ks.T, lower=True)
    ys, ym = np.ravel(gp._y_train_std)[0], np.ravel(gp._y_train_mean)[0]
    if full_cov:
        cov = (signal(U) - v.T @ v) * ys ** 2
        return mean * ys + ym, cov
    var = np.maximum(signal.diag(U) - np.sum(v ** 2, 0), 0.0) * ys ** 2
    return mean * ys + ym, var


def joint_samples(gp, U, S, rng):
    """S joint latent samples over the rows of U, shape (S, N)."""
    mean, cov = latent_posterior(gp, U, full_cov=True)
    cov = 0.5 * (cov + cov.T)
    jitter = 1e-10 * max(np.mean(np.diag(cov)), 1e-12)
    for _ in range(8):
        try:
            L = np.linalg.cholesky(cov + jitter * np.eye(len(mean)))
            break
        except np.linalg.LinAlgError:
            jitter *= 10
    else:
        raise np.linalg.LinAlgError('posterior covariance not positive definite')
    return mean[None] + rng.standard_normal((S, len(mean))) @ L.T


def marginal_samples(gp, U, rng, n=N_MARGINAL):
    mean, var = latent_posterior(gp, U)
    return mean[None] + np.sqrt(var)[None] * rng.standard_normal((n, len(mean)))


def _logit(x):
    x = np.clip(x, EPS, 1 - EPS)
    return np.log(x / (1 - x))


def _fwd(X, Mn, D):
    """Outputs -> GP-out targets."""
    return (_logit(np.asarray(X, float)),
            np.log(np.maximum(np.asarray(Mn, float), EPS)),
            np.log(np.maximum(np.asarray(D, float) - 1.0 + EPS, EPS)))


def _inv(zX, zMn, zD):
    return 1.0 / (1.0 + np.exp(-zX)), np.exp(zMn), np.exp(zD) + 1.0


def _summarize(samples, point):
    """samples: dict name -> (n, N); point: dict name -> (N,). Adds sd and quantile intervals."""
    res = dict(point)
    for k, s in samples.items():
        res[k + '_sd'] = s.std(0)
        res[k + '_lo1'], res[k + '_hi1'] = np.percentile(s, Q1, axis=0)
        res[k + '_lo2'], res[k + '_hi2'] = np.percentile(s, Q2, axis=0)
    return res


class Analytical:
    """Refitted analytical model, no uncertainty."""

    def fit(self, tau_min, R1, R2, X, Mn, D):
        self.p, self.refit_info = recalibrate(tau_min, R1, R2, X, Mn, D)
        return self

    def outputs(self, tau_min, R1, R2):
        with torch.no_grad():
            out = raft_model_batch(bo_to_model_inputs(tau_min, R1, R2, dtype=torch.float64), self.p).numpy()
        return out[:, 0], out[:, 1], out[:, 2]

    def predict(self, tau_min, R1, R2):
        X, Mn, D = self.outputs(tau_min, R1, R2)
        return dict(X=X, Mn=Mn, D=D, F=compute_F(Mn, D), Rate=compute_rate(X, R2, tau_min))


class GPOut:
    """GPs on logit X, log Mn, log(D - 1); F and Rate computed from the outputs."""

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, tau_min, R1, R2, X, Mn, D):
        U = to_unit(tau_min, R1, R2)
        self.gps = [make_gp().fit(U, z) for z in _fwd(X, Mn, D)]
        return self

    def _latent_to_outputs(self, Z, tau_min, R2):
        X, Mn, D = _inv(*Z)
        return dict(X=X, Mn=Mn, D=D, F=compute_F(Mn, D), Rate=compute_rate(X, R2, tau_min))

    def predict(self, tau_min, R1, R2):
        U = to_unit(tau_min, R1, R2)
        mu = [latent_posterior(gp, U)[0] for gp in self.gps]
        point = self._latent_to_outputs(mu, tau_min, R2)
        rng = np.random.default_rng([self.seed, 99])
        samp = self._latent_to_outputs([marginal_samples(gp, U, rng) for gp in self.gps],
                                       np.asarray(tau_min)[None], np.asarray(R2)[None])
        return _summarize(samp, point)

    def thompson(self, tau_min, R1, R2, S, rng):
        U = to_unit(tau_min, R1, R2)
        Z = [joint_samples(gp, U, S, rng) for gp in self.gps]
        out = self._latent_to_outputs(Z, np.asarray(tau_min)[None], np.asarray(R2)[None])
        return out['F'], out['Rate']


class GPObj:
    """GPs on log F and log Rate (outputs F and Rate only)."""

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, tau_min, R1, R2, X, Mn, D):
        U = to_unit(tau_min, R1, R2)
        F = compute_F(Mn, D)
        Rate = compute_rate(X, R2, tau_min)
        self.gps = [make_gp().fit(U, np.log(np.maximum(F, EPS))),
                    make_gp().fit(U, np.log(np.maximum(Rate, EPS)))]
        return self

    def predict(self, tau_min, R1, R2):
        U = to_unit(tau_min, R1, R2)
        point = {k: np.exp(latent_posterior(gp, U)[0]) for k, gp in zip(('F', 'Rate'), self.gps)}
        rng = np.random.default_rng([self.seed, 99])
        samp = {k: np.exp(marginal_samples(gp, U, rng)) for k, gp in zip(('F', 'Rate'), self.gps)}
        return _summarize(samp, point)

    def thompson(self, tau_min, R1, R2, S, rng):
        U = to_unit(tau_min, R1, R2)
        return tuple(np.exp(joint_samples(gp, U, S, rng)) for gp in self.gps)
