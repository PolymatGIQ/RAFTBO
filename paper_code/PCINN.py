"""
Physics-Informed Neural Network Training for RAFT Polymerization (Flow Reactor)

Trains three models with k-fold cross-validation:
1. Theory Model: Analytical model with CORRECT rate constants (baseline)
2. DDRNN: Data-DRiven Neural Network (no physics)
3. PCINN: Polymer Chemistry Informed Neural Network (data + correct physics derivatives)

Each experiment is an independent flow reactor run (no time series).
Results are visualized as parity plots with RMSE and R². Metrics are saved to an Excel file.
Output configuration is controlled by OUTPUT_ACTIVE and OUTPUT_MEASURED in config.py. See config.py for details.


Date: 2026-03-05
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.func import vmap, jacrev
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from raft_pytorch import raft_model_batch
from config import (
    ACTIVE_INDICES, ACTIVE_OUTPUT_NAMES, ALL_OUTPUT_NAMES, MEASURED_INDICES,
    MEASURED_OUTPUT_NAMES, N_OUTPUTS_PCINN, N_OUTPUTS_DDRNN,
    PDI_VALID_MIN_X, PDI_MEASURED_IDX, X_MEASURED_IDX)

# Reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Output directories
os.makedirs('results/models', exist_ok=True)
os.makedirs('results/plots', exist_ok=True)

# ============================================================================
# USER-CONFIGURABLE PARAMETERS
# ============================================================================

# Training
N_EPOCHS = 1200
LEARNING_RATE = 0.001
LAMBDA_DERIV = 0.1  # Weight for physics derivative loss
N_DOMAIN_SAMPLES = 32  # Random domain points per epoch for derivative loss

# Cross-validation
CV_FOLDS = 28

# Network architecture
HIDDEN_LAYERS_DDRNN = [32, 16]  # DDRNN
HIDDEN_LAYERS_PCINN = [64, 64]  # PCINN
ACTIVATION = 'tanh'  # 'tanh' or 'relu'

# Choose data (.pt) source
DATA_FILE = "data_gp_campaign"  # name of the .pt file in ./data (made by data_loader.py)

# ============================================================================
# NEURAL NETWORK ARCHITECTURE
# ============================================================================
ACTIVATIONS = {
    'tanh': nn.Tanh,
    'relu': nn.ReLU,
}


class RAFTNet(nn.Module):
    """
    Feedforward neural network for RAFT polymerization.
    5 inputs -> hidden layers -> n_outputs
    """
    def __init__(self, hidden_layers, n_outputs, activation=ACTIVATION):
        super(RAFTNet, self).__init__()

        act_fn = ACTIVATIONS[activation]

        layers = []
        in_size = 5
        for h in hidden_layers:
            layers.append(nn.Linear(in_size, h))
            layers.append(act_fn())
            in_size = h
        layers.append(nn.Linear(in_size, n_outputs))

        self.network = nn.Sequential(*layers)
        self.n_outputs = n_outputs

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.network(x)


# ============================================================================
# OUTPUT SLICING UTILITIES
# ============================================================================
def slice_active_outputs(full_outputs):
    """
    Slice full 4-output tensor to keep only active outputs.

    Parameters
    ----------
    full_outputs : torch.Tensor
        Shape (..., 4) - all outputs from raft_model_batch.

    Returns
    -------
    torch.Tensor
        Shape (..., n_active)
    """
    return full_outputs[..., ACTIVE_INDICES]


def slice_measured_from_active(active_outputs):
    """
    Slice active outputs to keep only measured outputs.

    Parameters
    ----------
    active_outputs : torch.Tensor
        Shape (..., n_active)

    Returns
    -------
    torch.Tensor
        Shape (..., n_measured)
    """
    return active_outputs[..., MEASURED_INDICES]


# ============================================================================
# NORMALIZATION UTILITIES
# ============================================================================
def compute_normalization_params(data):
    """Compute min/max normalization parameters from dataset."""
    inputs = data['inputs']
    outputs = data['outputs']

    input_min = inputs.min(dim=0)[0]
    input_max = inputs.max(dim=0)[0]
    output_min = outputs.min(dim=0)[0]
    output_max = outputs.max(dim=0)[0]

    # Avoid division by zero for constant features
    for mn, mx in [(input_min, input_max), (output_min, output_max)]:
        rng = mx - mn
        eps = torch.maximum(rng * 0.01, torch.ones_like(rng) * 0.01)
        mx[:] = torch.where(rng < 1e-6, mn + eps, mx)

    return {
        'input_min': input_min, 'input_max': input_max,
        'output_min': output_min, 'output_max': output_max
    }


def normalize(data, d_min, d_max):
    """Normalize data to [0, 1] given min and max."""
    return (data - d_min) / (d_max - d_min)


def denormalize(data, d_min, d_max):
    """Denormalize data from [0, 1] back to original scale."""
    return data * (d_max - d_min) + d_min


# ============================================================================
# PHYSICS-INFORMED LOSS - JACOBIAN COMPUTATION
# ============================================================================
def compute_model_jacobian_vmap(model, inputs_norm):
    """
    Compute Jacobian of model outputs w.r.t. normalized inputs using vmap+jacrev.
    Returns: (batch_size, n_outputs, 5)
    """
    def model_func(x):
        return model(x.unsqueeze(0)).squeeze(0)

    return vmap(jacrev(model_func))(inputs_norm)


def compute_theory_jacobian(inputs_norm, norm_params):
    """
    Compute theoretical Jacobian for ACTIVE outputs using correct rate constants
    in normalized space.

    Returns: (batch_size, n_active, 5)
    """
    inputs = denormalize(inputs_norm, norm_params['input_min'], norm_params['input_max'])
    inputs_grad = inputs.clone().detach().requires_grad_(True)

    # raft_model_batch returns all 4 outputs
    full_outputs = raft_model_batch(inputs_grad, perturbed=False)

    batch_size = inputs.shape[0]
    n_active = len(ACTIVE_INDICES)
    jacobian = torch.zeros(batch_size, n_active, 5)

    for i, out_idx in enumerate(ACTIVE_INDICES):
        for j in range(5):
            retain = not (i == n_active - 1 and j == 4)
            grad = torch.autograd.grad(full_outputs[:, out_idx].sum(), inputs_grad, retain_graph=retain, create_graph=False)[0]
            jacobian[:, i, j] = grad[:, j]

    # Convert to normalized space: ∂y_norm/∂x_norm = (∂y/∂x) * (Δx / Δy)
    for i in range(n_active):
        for j in range(5):
            scale = ((norm_params['input_max'][j] - norm_params['input_min'][j]) /
                     (norm_params['output_max'][i] - norm_params['output_min'][i]))
            jacobian[:, i, j] *= scale

    return jacobian


def sample_domain_points(n_points):
    """Sample random points in [0,1]^5 normalized input space."""
    return torch.rand(n_points, 5)


# ============================================================================
# NORMALIZATION PARAMS FOR DIFFERENT MODEL TYPES
# ============================================================================
def compute_norm_params_pcinn(train_in, train_out_active):
    """
    Compute normalization params for PCINN (all active outputs).
    """
    return compute_normalization_params({'inputs': train_in, 'outputs': train_out_active})


def compute_norm_params_ddrnn(train_in, train_out_measured):
    """
    Compute normalization params for DDRNN (measured outputs only).
    """
    return compute_normalization_params({'inputs': train_in, 'outputs': train_out_measured})


# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================
def train_ddrnn(model, train_inputs, train_outputs_measured, norm_params,
                pdi_valid_mask=None, n_epochs=N_EPOCHS, lr=LEARNING_RATE):
    """
    Train data-driven neural network on measured outputs only.

    Parameters
    ----------
    pdi_valid_mask : torch.Tensor or None
        Boolean mask of shape (N,). True = PDI data loss is valid for this sample.
        If None, all samples contribute to PDI loss (no masking).
    """
    optimizer = optim.Adam(model.parameters(), lr=lr)

    in_norm = normalize(train_inputs, norm_params['input_min'], norm_params['input_max'])
    out_norm = normalize(train_outputs_measured, norm_params['output_min'], norm_params['output_max'])

    # Build per-sample weight mask: shape (N, n_measured), all 1.0 by default
    # PDI column gets 0.0 for samples below the conversion validity threshold
    n_samples = train_inputs.shape[0]
    n_measured = out_norm.shape[1]
    sample_weights = torch.ones(n_samples, n_measured)

    if pdi_valid_mask is not None and PDI_MEASURED_IDX is not None:
        # Zero out PDI loss for samples where conversion is too low
        sample_weights[~pdi_valid_mask, PDI_MEASURED_IDX] = 0.0
        n_masked = (~pdi_valid_mask).sum().item()
        if n_masked > 0:
            print(f"    PDI validity mask: {n_masked}/{n_samples} samples excluded "
                  f"(X < {PDI_VALID_MIN_X})")

    losses = []
    for epoch in range(n_epochs):
        model.train()
        optimizer.zero_grad()
        pred = model(in_norm)
        # Weighted MSE: element-wise squared error × weight, then mean over valid entries
        sq_err = (pred - out_norm) ** 2 * sample_weights
        loss = sq_err.sum() / sample_weights.sum()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

        if (epoch + 1) % 200 == 0:
            print(f"    Epoch {epoch+1}/{n_epochs}, Loss: {loss.item():.6f}")

    return losses


def train_pcinn(model, train_inputs, train_outputs_active, norm_params,
                pdi_valid_mask=None, n_epochs=N_EPOCHS,
                lr=LEARNING_RATE, lambda_deriv=LAMBDA_DERIV, n_domain_samples=N_DOMAIN_SAMPLES):
    """
    Train physics-informed neural network.

    Data loss: computed only on measured outputs (subset of active).
    Derivative loss: computed on ALL active outputs.

    Parameters
    ----------
    pdi_valid_mask : torch.Tensor or None
        Boolean mask of shape (N,). True = PDI data loss is valid for this sample.
        If None, all samples contribute to PDI loss (no masking).
    """
    optimizer = optim.Adam(model.parameters(), lr=lr)

    in_norm = normalize(train_inputs, norm_params['input_min'], norm_params['input_max'])
    out_norm = normalize(train_outputs_active, norm_params['output_min'], norm_params['output_max'])

    # Measured subset for data loss
    out_norm_measured = out_norm[:, MEASURED_INDICES]

    # Build per-sample weight mask for the measured outputs: shape (N, n_measured)
    n_samples = train_inputs.shape[0]
    n_measured = len(MEASURED_INDICES)
    sample_weights = torch.ones(n_samples, n_measured)

    if pdi_valid_mask is not None and PDI_MEASURED_IDX is not None:
        sample_weights[~pdi_valid_mask, PDI_MEASURED_IDX] = 0.0
        n_masked = (~pdi_valid_mask).sum().item()
        if n_masked > 0:
            print(f"    PDI validity mask: {n_masked}/{n_samples} samples excluded "
                  f"(X < {PDI_VALID_MIN_X})")

    losses, data_losses, deriv_losses = [], [], []

    for epoch in range(n_epochs):
        model.train()
        optimizer.zero_grad()

        # Data loss - only measured outputs, with PDI validity masking
        pred_all = model(in_norm)
        pred_measured = pred_all[:, MEASURED_INDICES]
        sq_err = (pred_measured - out_norm_measured) ** 2 * sample_weights
        loss_data = sq_err.sum() / sample_weights.sum()

        # Derivative loss on random domain samples - all active outputs
        domain_samples = sample_domain_points(n_domain_samples)
        domain_samples.requires_grad_(True)
        model_jac = compute_model_jacobian_vmap(model, domain_samples)
        theory_jac = compute_theory_jacobian(domain_samples, norm_params)
        # Clamp theory Jacobian to prevent derivative loss spikes from singularities (PDI terms diverge as X→0, xn→0)
        # Without this, deriv loss could spike high and destabilizes training. Clamping turns these into bounded training signal.
        theory_jac = torch.nan_to_num(theory_jac, nan=0.0, posinf=50.0, neginf=-50.0)  # handle NaN gradients
        theory_jac = torch.clamp(theory_jac, min=-50.0, max=50.0)
        loss_deriv = nn.MSELoss()(model_jac, theory_jac)

        loss = loss_data + lambda_deriv * loss_deriv
        loss.backward()
        optimizer.step()

        losses.append(loss.item())
        data_losses.append(loss_data.item())
        deriv_losses.append(loss_deriv.item())

        if (epoch + 1) % 200 == 0:
            print(f"    Epoch {epoch+1}/{n_epochs}, Loss: {loss.item():.6f} "
                  f"(Data: {loss_data.item():.6f}, Deriv: {loss_deriv.item():.6f})")

    return losses, data_losses, deriv_losses


# ============================================================================
# METRICS
# ============================================================================
def compute_rmse(y_true, y_pred):
    return torch.sqrt(torch.mean((y_true - y_pred) ** 2)).item()


def compute_r2(y_true, y_pred):
    ss_res = torch.sum((y_true - y_pred) ** 2).item()
    ss_tot = torch.sum((y_true - y_true.mean()) ** 2).item()
    return 1 - ss_res / (ss_tot + 1e-10)


def compute_mae(y_true, y_pred):
    return torch.mean(torch.abs(y_true - y_pred)).item()


# ============================================================================
# K-FOLD CROSS-VALIDATION
# ============================================================================
def k_fold_cv(data, n_folds=CV_FOLDS, n_epochs=N_EPOCHS, lr=LEARNING_RATE, lambda_deriv=LAMBDA_DERIV):
    """
    Perform k-fold cross-validation.

    data['outputs'] should contain only ACTIVE outputs (n_active columns).
    Metrics are computed only for MEASURED outputs.
    """
    n_exp = data['n_experiments']
    inputs = data['inputs']
    outputs_active = data['outputs']  # (N, n_active)

    # Measured subset of the active outputs
    outputs_measured = slice_measured_from_active(outputs_active)

    # Random fold assignment
    indices = np.arange(n_exp)
    np.random.seed(42)
    np.random.shuffle(indices)
    fold_ids = np.zeros(n_exp, dtype=int)
    for i, idx in enumerate(indices):
        fold_ids[idx] = i % n_folds

    # Storage - predictions stored for measured outputs only (for metrics)
    all_predictions = {
        'theory': torch.zeros_like(outputs_measured),
        'ddrnn': torch.zeros_like(outputs_measured),
        'pcinn': torch.zeros_like(outputs_measured),
    }
    trained_models = {'ddrnn': [], 'pcinn': []}

    model_names = ['theory', 'ddrnn', 'pcinn']

    # Per-fold metrics storage
    fold_metrics = []

    print("\n" + "=" * 70)
    print(f"{n_folds}-FOLD CROSS-VALIDATION")
    print(f"Active outputs:   {ACTIVE_OUTPUT_NAMES}")
    print(f"Measured outputs: {MEASURED_OUTPUT_NAMES}")
    print("=" * 70)

    for fold in range(n_folds):
        print(f"\nFold {fold+1}/{n_folds}")
        print("-" * 70)

        test_mask = fold_ids == fold
        train_mask = ~test_mask
        print(f"  Train: {train_mask.sum()} experiments, "
              f"Test: {test_mask.sum()} experiments")

        train_in = inputs[train_mask]
        train_out_active = outputs_active[train_mask]
        train_out_measured = outputs_measured[train_mask]
        test_in = inputs[test_mask]
        test_out_measured = outputs_measured[test_mask]

        # PDI validity mask: exclude PDI data loss for samples with X below threshold
        # The mask is based on EXPERIMENTAL conversion (column X_MEASURED_IDX in measured outputs)
        if PDI_VALID_MIN_X > 0 and X_MEASURED_IDX is not None:
            train_X = train_out_measured[:, X_MEASURED_IDX]
            pdi_valid_mask = train_X >= PDI_VALID_MIN_X
        else:
            pdi_valid_mask = None

        # Fill NaN columns in active outputs with theory predictions for normalization
        train_out_active_filled = train_out_active.clone()
        nan_mask = torch.isnan(train_out_active_filled)
        if nan_mask.any():
            with torch.no_grad():
                theory_full = raft_model_batch(train_in, perturbed=False)
                theory_active = slice_active_outputs(theory_full)
            train_out_active_filled[nan_mask] = theory_active[nan_mask]

        # Normalization params (separate for PCINN and DDRNN)
        norm_params_pcinn = compute_norm_params_pcinn(train_in, train_out_active_filled)
        norm_params_ddrnn = compute_norm_params_ddrnn(train_in, train_out_measured)

        # 1. Theory
        print("\n  1. Theory Model (correct rate constants)...")
        with torch.no_grad():
            full_pred = raft_model_batch(test_in, perturbed=False)
            theory_active = slice_active_outputs(full_pred)
            theory_measured = slice_measured_from_active(theory_active)
        all_predictions['theory'][test_mask] = theory_measured

        # 2. DDRNN (measured outputs only)
        print("\n  2. DDRNN (data-driven, measured outputs only)...")
        ddrnn = RAFTNet(hidden_layers=HIDDEN_LAYERS_DDRNN, n_outputs=N_OUTPUTS_DDRNN)
        train_ddrnn(ddrnn, train_in, train_out_measured, norm_params_ddrnn,
                    pdi_valid_mask=pdi_valid_mask, n_epochs=n_epochs, lr=lr)
        ddrnn.eval()
        with torch.no_grad():
            t_norm = normalize(test_in, norm_params_ddrnn['input_min'], norm_params_ddrnn['input_max'])
            nn_pred = denormalize(ddrnn(t_norm), norm_params_ddrnn['output_min'], norm_params_ddrnn['output_max'])
        all_predictions['ddrnn'][test_mask] = nn_pred

        torch.save({
            'model_state_dict': ddrnn.state_dict(),
            'norm_params': norm_params_ddrnn,
            'fold': fold,
            'hidden_layers': HIDDEN_LAYERS_DDRNN,
            'activation': ACTIVATION,
            'n_outputs': N_OUTPUTS_DDRNN,
            'active_indices': ACTIVE_INDICES,
            'measured_indices': MEASURED_INDICES,
            'output_names': MEASURED_OUTPUT_NAMES,
            'model_type': 'ddrnn',
        }, f'./results/models/ddrnn_fold_{fold+1}.pt')
        trained_models['ddrnn'].append(ddrnn)

        # 3. PCINN (all active outputs, data loss on measured only)
        print("\n  3. PCINN (data + correct physics derivatives)...")
        pcinn = RAFTNet(hidden_layers=HIDDEN_LAYERS_PCINN, n_outputs=N_OUTPUTS_PCINN)
        train_pcinn(pcinn, train_in, train_out_active_filled, norm_params_pcinn,
                    pdi_valid_mask=pdi_valid_mask, n_epochs=n_epochs,
                    lr=lr, lambda_deriv=lambda_deriv, n_domain_samples=N_DOMAIN_SAMPLES)
        pcinn.eval()
        with torch.no_grad():
            t_norm = normalize(test_in, norm_params_pcinn['input_min'], norm_params_pcinn['input_max'])
            pcinn_pred_active = denormalize(pcinn(t_norm), norm_params_pcinn['output_min'], norm_params_pcinn['output_max'])
            pcinn_pred_measured = slice_measured_from_active(pcinn_pred_active)
        all_predictions['pcinn'][test_mask] = pcinn_pred_measured

        torch.save({
            'model_state_dict': pcinn.state_dict(),
            'norm_params': norm_params_pcinn,
            'fold': fold,
            'lambda_deriv': lambda_deriv,
            'hidden_layers': HIDDEN_LAYERS_PCINN,
            'activation': ACTIVATION,
            'n_outputs': N_OUTPUTS_PCINN,
            'active_indices': ACTIVE_INDICES,
            'measured_indices': MEASURED_INDICES,
            'output_names': ACTIVE_OUTPUT_NAMES,
            'model_type': 'pcinn',
        }, f'./results/models/pcinn_fold_{fold+1}.pt')
        trained_models['pcinn'].append(pcinn)

        # Compute per-fold metrics (measured outputs only)
        n_test = test_mask.sum()
        for m_name in model_names:
            preds_fold = all_predictions[m_name][test_mask]
            for j, out_name in enumerate(MEASURED_OUTPUT_NAMES):
                metrics_entry = {
                    'Fold': fold + 1,
                    'Model': m_name,
                    'Output': out_name,
                    'RMSE': compute_rmse(test_out_measured[:, j], preds_fold[:, j]),
                    'MAE': compute_mae(test_out_measured[:, j], preds_fold[:, j]),
                }
                # When using LOO-CV, per-fold R² is skipped (undefined for n=1).
                if n_test > 1:
                    metrics_entry['R2'] = compute_r2(test_out_measured[:, j], preds_fold[:, j])
                fold_metrics.append(metrics_entry)

    print("\n" + "=" * 70)
    print("CROSS-VALIDATION COMPLETE")

    return all_predictions, trained_models, fold_ids, pd.DataFrame(fold_metrics)


# ============================================================================
# VISUALIZATION - PARITY PLOTS
# ============================================================================
def plot_parity(data, predictions):
    """
    Create parity plots (predicted vs. experimental) for measured outputs.
    RMSE and R² shown in legend for each model.
    """
    outputs_active = data['outputs']
    outputs_measured = slice_measured_from_active(outputs_active)

    # Build output info from measured outputs
    output_info = []
    file_name_map = {
        'X': 'Result_X.png',
        'Mn': 'Result_Mn.png',
        'PDI': 'Result_PDI.png',
        'LF': 'Result_LF.png',
    }
    display_name_map = {
        'Conversion': 'Conversion',
        'Mn': 'Molar mass ($M_n$) [g/mol]',
        'PDI': 'Polydispersity (Đ)',
        'LF': 'Living fraction',
    }
    for idx, name in enumerate(MEASURED_OUTPUT_NAMES):
        output_info.append({
            'name': display_name_map.get(name, name),
            'idx': idx,
            'file': file_name_map.get(name, f'{name}.png'),
        })

    model_styles = {
        'theory': {'color': '#e74c3c', 'marker': 's', 'label': 'Theory'},
        'ddrnn': {'color': '#2ecc71', 'marker': '^', 'label': 'DDRNN'},
        'pcinn': {'color': '#3498db', 'marker': 'o', 'label': 'PCINN'},
    }

    for info in output_info:
        idx = info['idx']
        y_exp = outputs_measured[:, idx]

        fig, ax = plt.subplots(figsize=(7, 7))

        vmin = y_exp.min().item()
        vmax = y_exp.max().item()
        margin = (vmax - vmin) * 0.05
        ax.plot([vmin - margin, vmax + margin], [vmin - margin, vmax + margin], 'k--', linewidth=1, alpha=0.5)

        for m_name, style in model_styles.items():
            y_pred = predictions[m_name][:, idx]
            rmse = compute_rmse(y_exp, y_pred)
            r2 = compute_r2(y_exp, y_pred)

            ax.scatter(y_exp.numpy(), y_pred.numpy(),
                       c=style['color'], marker=style['marker'],
                       s=50, alpha=0.7, edgecolors='k', linewidths=0.3,
                       label=f"{style['label']}  RMSE={rmse:.4f}  R²={r2:.4f}")

        ax.set_xlabel(f'Experimental {info["name"]}', fontsize=12)
        ax.set_ylabel(f'Predicted {info["name"]}', fontsize=12)
        ax.set_title(f'{info["name"]} - Parity Plot', fontsize=14, fontweight='bold')
        ax.legend(fontsize=9, loc='upper left')
        ax.set_aspect('equal', adjustable='box')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'./results/plots/{info["file"]}', dpi=150, bbox_inches='tight')
        print(f"  Saved: results/plots/{info['file']}")
        plt.close()


# ============================================================================
# EXCEL METRICS EXPORT
# ============================================================================
def save_metrics_excel(fold_metrics_df, output_path='./results/metrics.xlsx'):
    """
    Save metrics to Excel with two sheets:
    - Per_Fold: detailed metrics for each fold × model × output
    - Summary: mean ± std across folds for each model × output
    """
    has_r2 = 'R2' in fold_metrics_df.columns

    grouped = fold_metrics_df.groupby(['Model', 'Output'])
    summary_rows = []
    for (model, output), group in grouped:
        row = {
            'Model': model,
            'Output': output,
            'RMSE_mean': group['RMSE'].mean(),
            'RMSE_std': group['RMSE'].std(),
            'MAE_mean': group['MAE'].mean(),
            'MAE_std': group['MAE'].std(),
        }
        if has_r2:
            row['R2_mean'] = group['R2'].mean()
            row['R2_std'] = group['R2'].std()
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows)

    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        fold_metrics_df.to_excel(writer, sheet_name='Per_Fold', index=False)
        summary_df.to_excel(writer, sheet_name='Summary', index=False)

    print(f"  Saved: {output_path}")


# ============================================================================
# CONSOLE METRICS TABLE
# ============================================================================
def print_metrics_table(fold_metrics_df):
    """Print summary metrics (mean ± std) to console."""
    has_r2 = 'R2' in fold_metrics_df.columns

    print("\n" + "=" * 70)
    print("METRICS SUMMARY (mean ± std across folds)")
    print(f"Measured outputs: {MEASURED_OUTPUT_NAMES}")
    print("=" * 70)
    header = f"{'Output':<14} {'Model':<10} {'RMSE':>16} {'MAE':>16}"
    if has_r2:
        header = f"{'Output':<14} {'Model':<10} {'RMSE':>16} {'R²':>16} {'MAE':>16}"
    print(header)
    print("-" * len(header))

    grouped = fold_metrics_df.groupby(['Output', 'Model'])
    model_order = ['theory', 'ddrnn', 'pcinn']

    for out_name in MEASURED_OUTPUT_NAMES:
        for m_name in model_order:
            g = grouped.get_group((out_name, m_name))
            line = (f"{out_name:<14} {m_name:<10} "
                    f"{g['RMSE'].mean():>7.4f}±{g['RMSE'].std():>6.4f} ")
            if has_r2:
                line += f"{g['R2'].mean():>7.4f}±{g['R2'].std():>6.4f} "
            line += f"{g['MAE'].mean():>7.4f}±{g['MAE'].std():>6.4f}"
            print(line)
        print("-" * len(header))


# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("PHYSICS-INFORMED NEURAL NETWORK TRAINING (FLOW REACTOR)")
    print("=" * 70)

    # Print output configuration
    print(f"\nOutput configuration:")
    print(f"  Active outputs:   {ACTIVE_OUTPUT_NAMES}")
    print(f"  Measured outputs: {MEASURED_OUTPUT_NAMES}")
    print(f"  PCINN outputs:     {N_OUTPUTS_PCINN}")
    print(f"  DDRNN outputs:  {N_OUTPUTS_DDRNN}")

    # Load data
    print("\nLoading experimental data...")
    raw_data = torch.load(f'./data/{DATA_FILE}.pt', weights_only=False)
    print(f"Loaded {raw_data['n_experiments']} independent experiments")

    # ------------------------------------------------------------------
    # Output column handling:
    #   - Data files may contain all 4 outputs (full) or only the active ones.
    #     If full (4 cols), slice to keep only active outputs.
    #     If already matching the active count, use as-is.
    #   - When preparing real data, save all 4 columns in the order defined by ALL_OUTPUT_NAMES.
    #     Fill unmeasured/inactive columns with NaN - they will be sliced out here automatically.
    # ------------------------------------------------------------------
    n_out_cols = raw_data['outputs'].shape[1]
    n_active = len(ACTIVE_INDICES)

    if n_out_cols == len(ALL_OUTPUT_NAMES):
        # Full outputs (e.g., from pseudo_gen.py or real data with NaN padding)
        outputs = slice_active_outputs(raw_data['outputs'])
    elif n_out_cols == n_active:
        # Already matches active config - use as-is
        outputs = raw_data['outputs']
    else:
        raise ValueError(
            f"Data has {n_out_cols} output columns, expected "
            f"{len(ALL_OUTPUT_NAMES)} (full) or {n_active} (active)."
        )

    # Safety check: ensure no NaN leaked into active outputs
    # (e.g., if OUTPUT_ACTIVE accidentally includes an unmeasured column)
    measured_outputs = slice_measured_from_active(outputs)
    if torch.isnan(measured_outputs).any():
        nan_cols = torch.where(torch.isnan(measured_outputs).any(dim=0))[0].tolist()
        nan_names = [MEASURED_OUTPUT_NAMES[i] for i in nan_cols]
        raise ValueError(
            f"NaN values found in measured output columns: {nan_names}. "
            f"Check that the data contains valid values for all measured outputs."
        )

    data = {
        'inputs': raw_data['inputs'],
        'outputs': outputs,
        'n_experiments': raw_data['n_experiments'],
    }

    print(f"\nTraining parameters:")
    print(f"  Epochs:             {N_EPOCHS}")
    print(f"  Learning rate:      {LEARNING_RATE}")
    print(f"  λ_deriv:            {LAMBDA_DERIV}")
    print(f"  Domain samples:     {N_DOMAIN_SAMPLES}")
    print(f"  CV folds:           {CV_FOLDS}")
    print(f"  DDRNN Hidden layers:   {HIDDEN_LAYERS_DDRNN}")
    print(f"  PCINN Hidden layers: {HIDDEN_LAYERS_PCINN}")
    print(f"  Activation:         {ACTIVATION}")
    if PDI_VALID_MIN_X > 0:
        print(f"  PDI validity:       X >= {PDI_VALID_MIN_X} (samples below excluded from PDI data loss)")
    else:
        print(f"  PDI validity:       disabled (all samples used)")

    # Run cross-validation
    predictions, trained_models, fold_ids, fold_metrics_df = k_fold_cv(data, n_folds=CV_FOLDS, n_epochs=N_EPOCHS,
                                                                       lr=LEARNING_RATE, lambda_deriv=LAMBDA_DERIV)

    # Metrics
    print_metrics_table(fold_metrics_df)

    # Save metrics to Excel
    print("\nSaving metrics...")
    save_metrics_excel(fold_metrics_df)

    # Parity plots
    print("\nGenerating parity plots...")
    plot_parity(data, predictions)

    print("\n" + "=" * 70)
    print("TRAINING COMPLETE!")
    print(f"\nModels saved in:  results/models/")
    print(f"Plots saved in:   results/plots/")
    print(f"Metrics saved in: results/metrics.xlsx")
