"""
Load Real Experimental Data for RAFT Polymerization (Flow Reactor)

Reads experimental data from an Excel file and converts it to a .pt file
compatible with PCINN.py training.

Expected Excel columns:
  Inputs:  M0, R0, I0, Temp, time
  Outputs: X, Mn, PDI

The output .pt file contains all 4 model outputs [X, Mn, PDI, LF]
with LF filled as NaN (not measured experimentally).

Date: 2026-03-05
"""

import os
import torch
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================================
# CONFIGURATION
# ============================================================================

INPUT_FILE = './data/data_gp_campaign.xlsx'
OUTPUT_PT = './data/data_gp_campaign.pt'

INPUT_COLS = ['M0', 'R0', 'I0', 'Temp', 'time']
OUTPUT_COLS = ['X', 'Mn', 'PDI']

# Output directories
os.makedirs('data', exist_ok=True)
os.makedirs('results/plots', exist_ok=True)


# ============================================================================
# DATA LOADING
# ============================================================================
def load_experimental_data(filepath):
    """
    Load experimental data from Excel and convert to .pt format.

    The output tensor has 4 columns matching ALL_OUTPUT_NAMES in config.py:
    [X, Mn, PDI, LF], with LF = NaN (unmeasured).

    Parameters
    ----------
    filepath : str
        Path to the Excel file.

    Returns
    -------
    dict
        'inputs':        torch.Tensor (N, 5)
        'outputs':       torch.Tensor (N, 4)
        'n_experiments': int
    """
    print(f"Loading experimental data from: {filepath}")
    df = pd.read_excel(filepath)

    # Validate columns
    missing_in = [c for c in INPUT_COLS if c not in df.columns]
    missing_out = [c for c in OUTPUT_COLS if c not in df.columns]
    if missing_in or missing_out:
        raise ValueError(
            f"Missing columns in {filepath}:\n"
            f"  Inputs:  {missing_in if missing_in else 'OK'}\n"
            f"  Outputs: {missing_out if missing_out else 'OK'}\n"
            f"  Found:   {df.columns.tolist()}"
        )

    n_exp = len(df)

    # Inputs: [M0, R0, I0, Temp, time]
    inputs = torch.tensor(df[INPUT_COLS].values, dtype=torch.float32)

    # Outputs: [X, Mn, PDI, LF]
    outputs = torch.full((n_exp, 4), float('nan'), dtype=torch.float32)
    outputs[:, 0] = torch.tensor(df['X'].values, dtype=torch.float32)
    outputs[:, 1] = torch.tensor(df['Mn'].values, dtype=torch.float32)
    outputs[:, 2] = torch.tensor(df['PDI'].values, dtype=torch.float32)
    # outputs[:, 3] = NaN (LF not measured), outputs initialized with float('nan')

    print(f"  Loaded {n_exp} experiments")
    print(f"  Inputs:  {INPUT_COLS}")
    print(f"  Outputs: X, Mn, PDI (PDI), LF (NaN)")

    return {
        'inputs': inputs,
        'outputs': outputs,
        'n_experiments': n_exp,
    }


# ============================================================================
# SAVE DATA
# ============================================================================
def save_data(data):
    """Save data to PyTorch file."""
    torch.save(data, OUTPUT_PT)
    print(f"Saved: {OUTPUT_PT}")


# ============================================================================
# VISUALIZATION
# ============================================================================
def visualize_data(data):
    """
    Visualize experimental data: outputs vs. each input variable.
    Creates a 3×5 grid: rows = measured outputs, columns = input variables.
    """
    inputs = data['inputs'].numpy()
    outputs = data['outputs'].numpy()

    input_names = ['M [mol/L]', 'R [mol/L]', 'I [mol/L]', 'Temp [°C]', 'time [s]']
    output_names = ['Conv.', '$M_n$ [g/mol]', 'Đ']

    fig, axes = plt.subplots(3, 5, figsize=(22, 10))
    fig.suptitle('Experimental Data (Flow Reactor)', fontsize=16, fontweight='bold')

    for i in range(3):
        for j in range(5):
            ax = axes[i, j]
            ax.scatter(inputs[:, j], outputs[:, i], c='steelblue', s=50, alpha=0.7, edgecolors='k', linewidths=0.3)
            ax.set_xlabel(input_names[j], fontsize=20)
            if j == 0:
                ax.set_ylabel(output_names[i], fontsize=22)
            ax.grid(True, alpha=0.3)
            ax.tick_params(labelsize=15)

    plt.tight_layout()
    plt.savefig('results/plots/data_gp_campaign.png', dpi=150, bbox_inches='tight')
    print("Figure is Saved.")
    plt.close()


# ============================================================================
# PRINT SUMMARY
# ============================================================================
def print_summary(data):
    """Print summary statistics."""
    inputs = data['inputs']
    outputs = data['outputs']

    print("\n" + "=" * 70)
    print("DATA SUMMARY")
    print("=" * 70)

    print("\nInputs:")
    input_names = ['M0', 'R0', 'I0', 'Temp', 'time']
    for i, name in enumerate(input_names):
        v = inputs[:, i]
        print(f"  {name:<16}: min={v.min():.4f}, max={v.max():.4f}, mean={v.mean():.4f}")

    print("\nOutputs:")
    output_names = ['X', 'Mn', 'PDI', 'LF']
    for i, name in enumerate(output_names):
        v = outputs[:, i]
        if torch.isnan(v).all():
            print(f"  {name:<16}: not measured (NaN)")
        else:
            print(f"  {name:<16}: min={v.min():.4f}, max={v.max():.4f}, mean={v.mean():.4f}")

    print("=" * 70)


# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("EXPERIMENTAL DATA LOADER (FLOW REACTOR)")
    print("=" * 70)
    print()

    data = load_experimental_data(INPUT_FILE)
    save_data(data)
    print_summary(data)
    visualize_data(data)

    print("\nData loading complete! Ready for training.")