"""
Gaussian Process surrogate for RAFT polymerization (Python, scikit-learn)

Fits separate GPs for Mn, PDI, and X
in the same log-normalized 3D input space (time, R1=RAFT/I, R2=M/RAFT)
used in the original R-based Bayesian optimization.

Also computes derived quantities:
  F    = sqrt((Mn/Mn_target - 1)^2 + (D - 1)^2)
  Rate = X * M0 * V * MW * 1000 / time   [mg/min]

Interface mirrors bo_pcinn.py so that bo_forward_validation.py can swap surrogates.

Note: the GP-BO campaign itself was run with the R script bo_gp_campaign.R, which
fits GPs to log F and log Rate directly. This class instead models Mn, D and X and
computes F and Rate from them; it is used for the forward validation only.

author: Glenn Clothier
version: 2026-03-05
"""

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel

# No warning
import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)
# ============================================================================
# CONSTANTS (must match the experimental setup)
# ============================================================================

RAFT0 = 0.13          # Fixed RAFT concentration [mol/L]
TEMP = 90.0           # Fixed temperature [°C]
V_REACTOR = 0.589e-3  # Reactor volume [L] (0.589 mL)
MW_MONOMER = 116.12   # HEA molecular weight [g/mol]
MN_TARGET = 2000.0    # Target Mn [g/mol]
D_TARGET = 1.0        # Target dispersity


# ============================================================================
# INPUT SPACE TRANSFORMATIONS
# ============================================================================

# Bounds for the BO search space (physical units)
# Union of the stage 1 and stage 2 bounds.
DEFAULT_BOUNDS = {
    'time_min': (0.1, 20.0),   # Time in minutes
    'R1':       (0.5, 10.0),   # RAFT/I ratio
    'R2':       (15.0, 36.0),  # M/RAFT ratio
}


def normalize_log(x, lo, hi):
    """Log-normalize x to [0, 1] given bounds [lo, hi]."""
    return (np.log(x) - np.log(lo)) / (np.log(hi) - np.log(lo))


def unnormalize_log(z, lo, hi):
    """Inverse of normalize_log: [0, 1] -> physical units."""
    return np.exp(np.log(lo) + z * (np.log(hi) - np.log(lo)))


def to_normalized(time_min, R1, R2, bounds=None):
    """
    Convert physical inputs to log-normalized [0, 1]^3.

    Parameters
    ----------
    time_min : array-like
        Residence time in minutes.
    R1 : array-like
        RAFT/I ratio.
    R2 : array-like
        M/RAFT ratio.
    bounds : dict or None
        Bounds for normalization. Uses DEFAULT_BOUNDS if None.

    Returns
    -------
    np.ndarray, shape (N, 3)
        Columns: [x1, x2, x3] in [0, 1].
    """
    if bounds is None:
        bounds = DEFAULT_BOUNDS
    x1 = normalize_log(np.asarray(time_min, dtype=float), *bounds['time_min'])
    x2 = normalize_log(np.asarray(R1, dtype=float),       *bounds['R1'])
    x3 = normalize_log(np.asarray(R2, dtype=float),       *bounds['R2'])
    return np.column_stack([x1, x2, x3])


def to_physical(Xn, bounds=None):
    """
    Convert normalized [0, 1]^3 back to physical units.

    Parameters
    ----------
    Xn : np.ndarray, shape (N, 3)
    bounds : dict or None

    Returns
    -------
    time_min, R1, R2 : np.ndarray
    """
    if bounds is None:
        bounds = DEFAULT_BOUNDS
    time_min = unnormalize_log(Xn[:, 0], *bounds['time_min'])
    R1       = unnormalize_log(Xn[:, 1], *bounds['R1'])
    R2       = unnormalize_log(Xn[:, 2], *bounds['R2'])
    return time_min, R1, R2


# ============================================================================
# DERIVED QUANTITIES
# ============================================================================

def compute_F(Mn, D, Mn_target=MN_TARGET, D_target=D_TARGET):
    """Compute the quality objective F."""
    return np.sqrt((Mn / Mn_target - 1) ** 2 + (D / D_target - 1) ** 2)


def compute_rate(X, R2, time_min):
    """
    Compute production rate [mg/min].

    Rate = X * [M]0 * V * MW * 1000 / time
    where [M]0 = R2 * RAFT0
    """
    M0 = np.asarray(R2) * RAFT0
    mass_mg = np.asarray(X) * M0 * V_REACTOR * MW_MONOMER * 1000  # mg
    return mass_mg / np.asarray(time_min)


# ============================================================================
# GP SURROGATE CLASS
# ============================================================================

class GPSurrogate:
    """
    Gaussian Process surrogate (Mn, D, X) for the forward validation.

    Fits separate GPs for log(Mn), log(D), and logit(X) in
    log-normalized input space.

    Parameters
    ----------
    bounds : dict or None
        Search space bounds. Uses DEFAULT_BOUNDS if None.
    random_state : int
        Random seed for GP fitting.
    """

    def __init__(self, bounds=None, random_state=42):
        self.bounds = bounds if bounds is not None else DEFAULT_BOUNDS
        self.random_state = random_state

        # GP models (created during fit)
        self.gp_Mn = None
        self.gp_D = None
        self.gp_X = None

        # Training data (physical units, stored for diagnostics)
        self.train_time_min = None
        self.train_R1 = None
        self.train_R2 = None
        self.train_Mn = None
        self.train_D = None
        self.train_X = None

    def _make_kernel(self):
        """Matérn 5/2 kernel (single length scale) plus a white-noise term."""
        return ConstantKernel(1.0) * Matern(nu=2.5) + WhiteKernel(noise_level=1e-4)

    def fit(self, time_min, R1, R2, Mn, D, X):
        """
        Fit GP surrogates on training data.

        Parameters
        ----------
        time_min : array-like, shape (N,)
            Residence time in minutes.
        R1 : array-like, shape (N,)
            RAFT/I ratio.
        R2 : array-like, shape (N,)
            M/RAFT ratio.
        Mn : array-like, shape (N,)
            Number-average molecular weight [g/mol].
        D : array-like, shape (N,)
            Dispersity (PDI).
        X : array-like, shape (N,)
            Conversion (X).
        """
        # Store training data
        self.train_time_min = np.asarray(time_min, dtype=float)
        self.train_R1 = np.asarray(R1, dtype=float)
        self.train_R2 = np.asarray(R2, dtype=float)
        self.train_Mn = np.asarray(Mn, dtype=float)
        self.train_D = np.asarray(D, dtype=float)
        self.train_X = np.asarray(X, dtype=float)

        # Normalize inputs
        Xn = to_normalized(self.train_time_min, self.train_R1, self.train_R2,
                           bounds=self.bounds)

        # Transform outputs (log for Mn and D, logit for X)
        eps = 1e-6
        y_Mn = np.log(np.maximum(self.train_Mn, eps))
        y_D = np.log(np.maximum(self.train_D - 1.0 + eps, eps))  # log(D-1) since D >= 1
        y_X = np.log(np.clip(self.train_X, eps, 1 - eps) /
                      (1 - np.clip(self.train_X, eps, 1 - eps)))  # logit

        # Fit GPs
        self.gp_Mn = GaussianProcessRegressor(
            kernel=self._make_kernel(), n_restarts_optimizer=5,
            random_state=self.random_state, normalize_y=True)
        self.gp_Mn.fit(Xn, y_Mn)

        self.gp_D = GaussianProcessRegressor(
            kernel=self._make_kernel(), n_restarts_optimizer=5,
            random_state=self.random_state, normalize_y=True)
        self.gp_D.fit(Xn, y_D)

        self.gp_X = GaussianProcessRegressor(
            kernel=self._make_kernel(), n_restarts_optimizer=5,
            random_state=self.random_state, normalize_y=True)
        self.gp_X.fit(Xn, y_X)

    def predict(self, time_min, R1, R2, return_std=False):
        """
        Predict Mn, D, X (and derived F, Rate) at new conditions.

        Parameters
        ----------
        time_min : array-like, shape (N,)
        R1 : array-like, shape (N,)
        R2 : array-like, shape (N,)
        return_std : bool
            If True, also return prediction std for each output.

        Returns
        -------
        dict with keys:
            'Mn', 'D', 'X', 'F', 'Rate' : np.ndarray, shape (N,)
            If return_std: also 'Mn_std', 'D_std', 'X_std'
        """
        time_min = np.asarray(time_min, dtype=float)
        R1 = np.asarray(R1, dtype=float)
        R2 = np.asarray(R2, dtype=float)

        Xn = to_normalized(time_min, R1, R2, bounds=self.bounds)
        eps = 1e-6

        # Predict in transformed space
        if return_std:
            mu_Mn, std_Mn = self.gp_Mn.predict(Xn, return_std=True)
            mu_D, std_D = self.gp_D.predict(Xn, return_std=True)
            mu_X, std_X = self.gp_X.predict(Xn, return_std=True)
        else:
            mu_Mn = self.gp_Mn.predict(Xn)
            mu_D = self.gp_D.predict(Xn)
            mu_X = self.gp_X.predict(Xn)

        # Back-transform
        pred_Mn = np.exp(mu_Mn)
        pred_D = np.exp(mu_D) + 1.0  # inverse of log(D-1)
        pred_X = 1.0 / (1.0 + np.exp(-mu_X))  # inverse logit

        # Enforce physical bounds
        pred_Mn = np.maximum(pred_Mn, 0.0)
        pred_D = np.maximum(pred_D, 1.0)
        pred_X = np.clip(pred_X, 0.0, 1.0)

        # Derived quantities
        pred_F = compute_F(pred_Mn, pred_D)
        pred_Rate = compute_rate(pred_X, R2, time_min)

        result = {
            'Mn': pred_Mn,
            'D': pred_D,
            'X': pred_X,
            'F': pred_F,
            'Rate': pred_Rate,
        }

        if return_std:
            # Approximate std in physical space via delta method
            result['Mn_std'] = pred_Mn * std_Mn  # d/dmu exp(mu) = exp(mu)
            result['D_std'] = np.exp(mu_D) * std_D
            result['X_std'] = pred_X * (1 - pred_X) * std_X  # d/dmu sigmoid(mu)

        return result

    def predict_log_F_with_std(self, time_min, R1, R2):
        """
        Predict log(F) and its uncertainty for acquisition functions.

        Uses the separate Mn and D GPs to compute F, with uncertainty
        propagated via sampling (more accurate than delta method for F).

        Parameters
        ----------
        time_min, R1, R2 : array-like, shape (N,)

        Returns
        -------
        F_mean : np.ndarray, shape (N,)
        F_std : np.ndarray, shape (N,)
        """
        Xn = to_normalized(np.asarray(time_min), np.asarray(R1),
                           np.asarray(R2), bounds=self.bounds)
        n_samples = 200

        mu_Mn, std_Mn = self.gp_Mn.predict(Xn, return_std=True)
        mu_D, std_D = self.gp_D.predict(Xn, return_std=True)

        rng = np.random.RandomState(self.random_state)
        F_samples = np.zeros((Xn.shape[0], n_samples))
        for s in range(n_samples):
            Mn_s = np.exp(mu_Mn + std_Mn * rng.randn(len(mu_Mn)))
            D_s = np.exp(mu_D + std_D * rng.randn(len(mu_D))) + 1.0
            F_samples[:, s] = compute_F(Mn_s, D_s)

        return F_samples.mean(axis=1), F_samples.std(axis=1)


# ============================================================================
# LOO-CV EVALUATION
# ============================================================================

def loo_cv_gp(time_min, R1, R2, Mn, D, X, bounds=None, random_state=42):
    """
    Leave-one-out cross-validation for GP surrogate.

    Parameters
    ----------
    time_min, R1, R2, Mn, D, X : array-like, shape (N,)
        Full dataset in physical units.
    bounds : dict or None
    random_state : int

    Returns
    -------
    predictions : dict
        'Mn', 'D', 'X', 'F', 'Rate' : np.ndarray, shape (N,)
        LOO predictions for each point.
    """
    N = len(time_min)
    time_min = np.asarray(time_min, dtype=float)
    R1 = np.asarray(R1, dtype=float)
    R2 = np.asarray(R2, dtype=float)
    Mn = np.asarray(Mn, dtype=float)
    D = np.asarray(D, dtype=float)
    X = np.asarray(X, dtype=float)

    preds = {k: np.zeros(N) for k in ['Mn', 'D', 'X', 'F', 'Rate']}

    for i in range(N):
        mask = np.ones(N, dtype=bool)
        mask[i] = False

        gp = GPSurrogate(bounds=bounds, random_state=random_state)
        gp.fit(time_min[mask], R1[mask], R2[mask], Mn[mask], D[mask], X[mask])

        result = gp.predict(time_min[i:i+1], R1[i:i+1], R2[i:i+1])
        for k in preds:
            preds[k][i] = result[k][0]

    return preds


# ============================================================================
# STAGED EVALUATION (forward validation)
# ============================================================================

def staged_predict_gp(time_min, R1, R2, Mn, D, X, n_train, bounds=None, random_state=42):
    """
    Train GP on the first n_train points, predict on the rest.

    Parameters
    ----------
    time_min, R1, R2, Mn, D, X : array-like, shape (N,)
        Full dataset.
    n_train : int
        Number of training points (use first n_train rows).
    bounds : dict or None
    random_state : int

    Returns
    -------
    predictions : dict
        'Mn', 'D', 'X', 'F', 'Rate' : np.ndarray, shape (N - n_train,)
        Predictions for held-out points.
    actuals : dict
        Same keys, actual values for held-out points.
    """
    time_min = np.asarray(time_min, dtype=float)
    R1 = np.asarray(R1, dtype=float)
    R2 = np.asarray(R2, dtype=float)
    Mn = np.asarray(Mn, dtype=float)
    D = np.asarray(D, dtype=float)
    X = np.asarray(X, dtype=float)

    # Train on first n_train
    gp = GPSurrogate(bounds=bounds, random_state=random_state)
    gp.fit(time_min[:n_train], R1[:n_train], R2[:n_train],
           Mn[:n_train], D[:n_train], X[:n_train])

    # Predict on held-out
    predictions = gp.predict(time_min[n_train:], R1[n_train:], R2[n_train:])

    # Actuals
    actuals = {
        'Mn': Mn[n_train:],
        'D': D[n_train:],
        'X': X[n_train:],
        'F': compute_F(Mn[n_train:], D[n_train:]),
        'Rate': compute_rate(X[n_train:], R2[n_train:], time_min[n_train:]),
    }

    return predictions, actuals
