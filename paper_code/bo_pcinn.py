"""
PCINN surrogate wrapper for RAFT polymerization (Bayesian optimization)

Wraps the PCINN training pipeline to serve as a surrogate model for Bayesian
optimization. Provides the same interface as bo_gp.py so that
bo_forward_validation.py can swap surrogates.

Inputs are in the BO search space (time_min, R1, R2) and are mapped
to the PCINN input space (M0, R0, I0, T, t) via fixed experimental
conditions ([RAFT] = 0.13 M, T = 90 °C).

Training uses LOO-CV (same as PCINN.py) and the ensemble of fold models
provides uncertainty estimates.

Date: 2026-03-05
"""

import torch
import numpy as np


from PCINN import (
    RAFTNet, train_pcinn,
    normalize, denormalize,
    compute_norm_params_pcinn,
    slice_active_outputs, slice_measured_from_active,
    HIDDEN_LAYERS_PCINN, N_OUTPUTS_PCINN, ACTIVATION,
    N_EPOCHS, LEARNING_RATE, LAMBDA_DERIV, N_DOMAIN_SAMPLES,
)
from raft_pytorch import raft_model_batch
from config import ACTIVE_OUTPUT_NAMES, MEASURED_OUTPUT_NAMES, PDI_VALID_MIN_X, PDI_MEASURED_IDX, X_MEASURED_IDX
from bo_gp import compute_F, compute_rate, RAFT0, TEMP, V_REACTOR, MW_MONOMER


# ============================================================================
# MAPPING: BO SPACE -> PCINN INPUT SPACE
# ============================================================================

def bo_to_pcinn_inputs(time_min, R1, R2):
    """
    Map BO search space variables to PCINN model inputs.

    BO space:    (time_min, R1=RAFT/I, R2=M/RAFT)
    PCINN space: (M0, R0, I0, T, t)

    Fixed conditions: [RAFT] = 0.13 M, T = 90 °C

    Parameters
    ----------
    time_min : array-like, shape (N,)
        Residence time in minutes.
    R1 : array-like, shape (N,)
        RAFT/I molar ratio.
    R2 : array-like, shape (N,)
        M/RAFT molar ratio.

    Returns
    -------
    torch.Tensor, shape (N, 5)
        Columns: [M0, R0, I0, T_celsius, t_seconds]
    """
    time_min = np.asarray(time_min, dtype=np.float32)
    R1 = np.asarray(R1, dtype=np.float32)
    R2 = np.asarray(R2, dtype=np.float32)

    M0 = R2 * RAFT0          # [M] = [M/RAFT] * [RAFT]
    R0 = np.full_like(M0, RAFT0)  # [RAFT] = 0.13 M (fixed)
    I0 = RAFT0 / R1          # [I] = [RAFT] / [RAFT/I]
    T = np.full_like(M0, TEMP)    # 90 °C (fixed)
    t = time_min * 60.0       # Convert minutes to seconds

    inputs = np.column_stack([M0, R0, I0, T, t])
    return torch.tensor(inputs, dtype=torch.float32)


# ============================================================================
# PCINN SURROGATE CLASS
# ============================================================================

class PCINNSurrogate:
    """
    PCINN surrogate for Bayesian optimization.

    Trains a PCINN model on the provided data using the same architecture
    and training procedure as PCINN.py. Uses LOO-CV for ensemble predictions.

    Parameters
    ----------
    n_epochs : int
        Training epochs per fold.
    lr : float
        Learning rate.
    lambda_deriv : float
        Weight for physics derivative loss.
    n_domain_samples : int
        Random domain points per epoch for derivative loss.
    verbose : bool
        Print training progress.
    """

    def __init__(self, n_epochs=N_EPOCHS, lr=LEARNING_RATE,
                 lambda_deriv=LAMBDA_DERIV, n_domain_samples=N_DOMAIN_SAMPLES,
                 verbose=False):
        self.n_epochs = n_epochs
        self.lr = lr
        self.lambda_deriv = lambda_deriv
        self.n_domain_samples = n_domain_samples
        self.verbose = verbose

        # Trained models (list of dicts with 'model' and 'norm_params')
        self.ensemble = []

        # Training data (stored for diagnostics)
        self.train_time_min = None
        self.train_R1 = None
        self.train_R2 = None

    def _prepare_data(self, time_min, R1, R2, Mn, D, X):
        """
        Convert BO-space data to PCINN training format.

        Returns
        -------
        inputs : torch.Tensor, shape (N, 5)
        outputs_active : torch.Tensor, shape (N, n_active)
            Active outputs with NaN for unmeasured (LF).
        outputs_measured : torch.Tensor, shape (N, n_measured)
            Measured outputs only.
        """
        inputs = bo_to_pcinn_inputs(time_min, R1, R2)

        N = len(time_min)
        # Build full 4-output tensor: [X, Mn, PDI, LF]
        full_outputs = torch.full((N, 4), float('nan'), dtype=torch.float32)
        full_outputs[:, 0] = torch.tensor(np.asarray(X, dtype=np.float32))
        full_outputs[:, 1] = torch.tensor(np.asarray(Mn, dtype=np.float32))
        full_outputs[:, 2] = torch.tensor(np.asarray(D, dtype=np.float32))
        # LF = NaN (unmeasured)

        # Slice to active outputs
        outputs_active = slice_active_outputs(full_outputs)
        outputs_measured = slice_measured_from_active(outputs_active)

        return inputs, outputs_active, outputs_measured

    def _compute_pdi_mask(self, X_values):
        """
        Compute PDI validity mask from experimental conversion values.

        Returns None (no masking) if PDI_VALID_MIN_X is 0 or PDI is not measured.
        """
        if PDI_VALID_MIN_X > 0 and X_MEASURED_IDX is not None:
            X_tensor = torch.tensor(np.asarray(X_values, dtype=np.float32))
            return X_tensor >= PDI_VALID_MIN_X
        return None

    def fit(self, time_min, R1, R2, Mn, D, X):
        """
        Train a single PCINN model on all provided data (no CV).

        Parameters
        ----------
        time_min, R1, R2, Mn, D, X : array-like, shape (N,)
        """
        self.train_time_min = np.asarray(time_min, dtype=float)
        self.train_R1 = np.asarray(R1, dtype=float)
        self.train_R2 = np.asarray(R2, dtype=float)

        inputs, outputs_active, outputs_measured = self._prepare_data(
            time_min, R1, R2, Mn, D, X)

        # Fill NaN with theory predictions for normalization
        outputs_active_filled = outputs_active.clone()
        nan_mask = torch.isnan(outputs_active_filled)
        if nan_mask.any():
            with torch.no_grad():
                theory_full = raft_model_batch(inputs, perturbed=False)
                theory_active = slice_active_outputs(theory_full)
            outputs_active_filled[nan_mask] = theory_active[nan_mask]

        norm_params = compute_norm_params_pcinn(inputs, outputs_active_filled)
        pdi_valid_mask = self._compute_pdi_mask(X)

        model = RAFTNet(hidden_layers=HIDDEN_LAYERS_PCINN,
                        n_outputs=N_OUTPUTS_PCINN, activation=ACTIVATION)

        # Suppress printing unless verbose
        if not self.verbose:
            import io, contextlib
            with contextlib.redirect_stdout(io.StringIO()):
                train_pcinn(model, inputs, outputs_active_filled, norm_params,
                            pdi_valid_mask=pdi_valid_mask,
                            n_epochs=self.n_epochs, lr=self.lr,
                            lambda_deriv=self.lambda_deriv,
                            n_domain_samples=self.n_domain_samples)
        else:
            train_pcinn(model, inputs, outputs_active_filled, norm_params,
                        pdi_valid_mask=pdi_valid_mask,
                        n_epochs=self.n_epochs, lr=self.lr,
                        lambda_deriv=self.lambda_deriv,
                        n_domain_samples=self.n_domain_samples)

        model.eval()
        self.ensemble = [{'model': model, 'norm_params': norm_params}]

    def fit_loo(self, time_min, R1, R2, Mn, D, X):
        """
        Train PCINN with LOO-CV, storing all fold models as an ensemble.

        Parameters
        ----------
        time_min, R1, R2, Mn, D, X : array-like, shape (N,)
        """
        self.train_time_min = np.asarray(time_min, dtype=float)
        self.train_R1 = np.asarray(R1, dtype=float)
        self.train_R2 = np.asarray(R2, dtype=float)
        self.ensemble = []

        N = len(time_min)
        X_arr = np.asarray(X, dtype=np.float32)
        inputs, outputs_active, outputs_measured = self._prepare_data(
            time_min, R1, R2, Mn, D, X)

        for i in range(N):
            mask = torch.ones(N, dtype=torch.bool)
            mask[i] = False

            train_in = inputs[mask]
            train_out_active = outputs_active[mask]

            # PDI validity mask for this fold's training set
            train_X = X_arr[mask.numpy()]
            pdi_valid_mask = self._compute_pdi_mask(train_X)

            # Fill NaN with theory
            train_out_filled = train_out_active.clone()
            nan_mask = torch.isnan(train_out_filled)
            if nan_mask.any():
                with torch.no_grad():
                    theory_full = raft_model_batch(train_in, perturbed=False)
                    theory_active = slice_active_outputs(theory_full)
                train_out_filled[nan_mask] = theory_active[nan_mask]

            norm_params = compute_norm_params_pcinn(train_in, train_out_filled)

            model = RAFTNet(hidden_layers=HIDDEN_LAYERS_PCINN,
                            n_outputs=N_OUTPUTS_PCINN, activation=ACTIVATION)

            if not self.verbose:
                import io, contextlib
                with contextlib.redirect_stdout(io.StringIO()):
                    train_pcinn(model, train_in, train_out_filled, norm_params,
                                pdi_valid_mask=pdi_valid_mask,
                                n_epochs=self.n_epochs, lr=self.lr,
                                lambda_deriv=self.lambda_deriv,
                                n_domain_samples=self.n_domain_samples)
            else:
                print(f"  LOO fold {i+1}/{N}")
                train_pcinn(model, train_in, train_out_filled, norm_params,
                            pdi_valid_mask=pdi_valid_mask,
                            n_epochs=self.n_epochs, lr=self.lr,
                            lambda_deriv=self.lambda_deriv,
                            n_domain_samples=self.n_domain_samples)

            model.eval()
            self.ensemble.append({'model': model, 'norm_params': norm_params})

    def predict(self, time_min, R1, R2, return_std=False):
        """
        Predict using ensemble (mean ± std across fold models).

        Parameters
        ----------
        time_min, R1, R2 : array-like, shape (N,)
        return_std : bool

        Returns
        -------
        dict with keys:
            'Mn', 'D', 'X', 'F', 'Rate' : np.ndarray, shape (N,)
            If return_std: also 'Mn_std', 'D_std', 'X_std'
        """
        inputs = bo_to_pcinn_inputs(time_min, R1, R2)
        time_min = np.asarray(time_min, dtype=float)
        R2 = np.asarray(R2, dtype=float)

        all_preds = []  # list of (N, n_active) arrays

        for entry in self.ensemble:
            model = entry['model']
            p = entry['norm_params']

            with torch.no_grad():
                in_norm = normalize(inputs, p['input_min'], p['input_max'])
                out_norm = model(in_norm)
                pred_active = denormalize(out_norm, p['output_min'],
                                          p['output_max'])
            all_preds.append(pred_active.numpy())

        all_preds = np.stack(all_preds)  # (n_models, N, n_active)
        mean_active = all_preds.mean(axis=0)  # (N, n_active)
        std_active = all_preds.std(axis=0)

        # Map active output indices to names
        # ACTIVE_OUTPUT_NAMES = ['X', 'Mn', 'PDI', 'LF'] (when all active)
        name_to_idx = {name: i for i, name in enumerate(ACTIVE_OUTPUT_NAMES)}

        pred_X = mean_active[:, name_to_idx['X']]
        pred_Mn = mean_active[:, name_to_idx['Mn']]
        pred_D = mean_active[:, name_to_idx['PDI']]

        # Enforce physical bounds
        pred_X = np.clip(pred_X, 0.0, 1.0)
        pred_Mn = np.maximum(pred_Mn, 0.0)
        pred_D = np.maximum(pred_D, 1.0)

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
            result['Mn_std'] = std_active[:, name_to_idx['Mn']]
            result['D_std'] = std_active[:, name_to_idx['PDI']]
            result['X_std'] = std_active[:, name_to_idx['X']]

        return result


# ============================================================================
# THEORY SURROGATE (baseline)
# ============================================================================

class TheorySurrogate:
    """
    Theory model baseline (no training needed).
    Uses the analytical RAFT model with correct rate constants.
    """

    def predict(self, time_min, R1, R2, return_std=False):
        """
        Predict using analytical RAFT model.

        Parameters
        ----------
        time_min, R1, R2 : array-like, shape (N,)
        return_std : bool (ignored, always returns zeros)

        Returns
        -------
        dict with keys: 'Mn', 'D', 'X', 'F', 'Rate'
        """
        inputs = bo_to_pcinn_inputs(time_min, R1, R2)
        time_min = np.asarray(time_min, dtype=float)
        R2 = np.asarray(R2, dtype=float)

        with torch.no_grad():
            full_outputs = raft_model_batch(inputs, perturbed=False)

        outputs_np = full_outputs.numpy()
        pred_X = outputs_np[:, 0]
        pred_Mn = outputs_np[:, 1]
        pred_D = outputs_np[:, 2]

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
            N = len(time_min)
            result['Mn_std'] = np.zeros(N)
            result['D_std'] = np.zeros(N)
            result['X_std'] = np.zeros(N)

        return result


# ============================================================================
# STAGED EVALUATION (forward validation)
# ============================================================================

def staged_predict_pcinn(time_min, R1, R2, Mn, D, X, n_train,
                         use_loo=True, verbose=False, **kwargs):
    """
    Train PCINN on the first n_train points, predict on the rest.

    Parameters
    ----------
    time_min, R1, R2, Mn, D, X : array-like, shape (N,)
        Full dataset.
    n_train : int
        Number of training points.
    use_loo : bool
        If True, use LOO-CV for ensemble. If False, train single model.
    verbose : bool
    **kwargs : passed to PCINNSurrogate constructor.

    Returns
    -------
    predictions : dict
        'Mn', 'D', 'X', 'F', 'Rate' for held-out points.
    actuals : dict
        Actual values for held-out points.
    """
    time_min = np.asarray(time_min, dtype=float)
    R1 = np.asarray(R1, dtype=float)
    R2 = np.asarray(R2, dtype=float)
    Mn = np.asarray(Mn, dtype=float)
    D = np.asarray(D, dtype=float)
    X = np.asarray(X, dtype=float)

    surrogate = PCINNSurrogate(verbose=verbose, **kwargs)
    if use_loo:
        surrogate.fit_loo(time_min[:n_train], R1[:n_train], R2[:n_train],
                          Mn[:n_train], D[:n_train], X[:n_train])
    else:
        surrogate.fit(time_min[:n_train], R1[:n_train], R2[:n_train],
                      Mn[:n_train], D[:n_train], X[:n_train])

    predictions = surrogate.predict(time_min[n_train:], R1[n_train:],
                                    R2[n_train:])
    actuals = {
        'Mn': Mn[n_train:],
        'D': D[n_train:],
        'X': X[n_train:],
        'F': compute_F(Mn[n_train:], D[n_train:]),
        'Rate': compute_rate(X[n_train:], R2[n_train:], time_min[n_train:]),
    }

    return predictions, actuals


def staged_predict_theory(time_min, R1, R2, Mn, D, X, n_train):
    """
    Theory model predictions for held-out points (no training needed).

    Parameters
    ----------
    time_min, R1, R2, Mn, D, X : array-like, shape (N,)
    n_train : int

    Returns
    -------
    predictions, actuals : dict
    """
    time_min = np.asarray(time_min, dtype=float)
    R1 = np.asarray(R1, dtype=float)
    R2 = np.asarray(R2, dtype=float)
    Mn = np.asarray(Mn, dtype=float)
    D = np.asarray(D, dtype=float)
    X = np.asarray(X, dtype=float)

    theory = TheorySurrogate()
    predictions = theory.predict(time_min[n_train:], R1[n_train:],
                                 R2[n_train:])
    actuals = {
        'Mn': Mn[n_train:],
        'D': D[n_train:],
        'X': X[n_train:],
        'F': compute_F(Mn[n_train:], D[n_train:]),
        'Rate': compute_rate(X[n_train:], R2[n_train:], time_min[n_train:]),
    }

    return predictions, actuals
