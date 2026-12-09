"""
bo_pareto.py: Pareto front plots for the GP-BO and PCINN-BO campaigns

Static (matplotlib) and interactive (Plotly) plots of production rate vs F, for one
campaign or both side by side, with Pareto fronts at matched experiment counts.

Usage:
    python bo_pareto.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import plotly.graph_objects as go

# ============================================================================
# USER-CONFIGURABLE PARAMETERS
# ============================================================================

# --- Data files ---
# PCINN-BO campaign (9 initial experiments followed by the PCINN-BO experiments)
PCINN_BO_FILE = './data/data_pcinn_campaign.xlsx'

# GP-BO campaign (9 initial experiments followed by the GP-BO experiments)
GP_BO_FILE = './data/data_gp_campaign.xlsx'

# --- Comparison mode ---
# If True:  load BOTH files and overlay GP-BO vs PCINN-BO Pareto fronts
# If False: load only the selected campaign (SELECTED_CAMPAIGN)
COMPARISON_MODE = True
SELECTED_CAMPAIGN = 'PCINN'  # select 'PCINN' or 'GP'

# --- Group definitions (row indices, 0-based) ---
# Row indices in the Excel files (0-based)
GROUPS = {
    'Initial design': list(range(0, 9)),       # Rows 0–8  (9 experiments)
    'GP-BO stage 1':         list(range(9, 19)),      # Rows 9–18 (10 experiments)
    'GP-BO stage 2':         list(range(19, 28)),      # Rows 19–27 (9 experiments)
    'PCINN-BO':              list(range(9, 100)),      # Rows 9+ in PCINN file (auto-clipped)
}

# --- Key experiments to annotate (0-based row index → label) ---
# In GP-BO file:
KEY_EXPERIMENTS_GP = {
    23: '#24 (GP best)',   # Experiment 24 (0-indexed as 23)
}
# In PCINN-BO file:
KEY_EXPERIMENTS_PCINN = {
}

# --- Physical constants ---
RAFT0        = 0.13       # Fixed RAFT concentration [mol/L]
V_REACTOR    = 0.589e-3   # Reactor volume [L]
MW_MONOMER   = 116.12     # HEA molecular weight [g/mol]
MN_TARGET    = 2000.0     # Target Mn [g/mol]
D_TARGET     = 1.0        # Target dispersity

# --- Pareto front comparison: number of experiments to compare at ---
# When COMPARISON_MODE = True, overlay fronts at these experiment counts
COMPARE_AT_N = [14, 19, 28]   # e.g., after 14, 19, and all experiments

# --- Output ---
OUTPUT_DIR = './results/pareto'
os.makedirs(OUTPUT_DIR, exist_ok=True)
DPI = 300

# --- Plot type to generate ---
# Options: 'png', 'pdf', 'html'
# Change this value and re-run the script
PLOT_TYPE = 'png'


# ============================================================================
# HELPER: build the mode tag for filenames
# ============================================================================

def _mode_tag(comparison_mode):
    """Return a short string for embedding in filenames."""
    if comparison_mode:
        return 'comparison'
    return SELECTED_CAMPAIGN.upper()   # 'PCINN' or 'GP'


# ============================================================================
# HELPER: build campaign-specific groups and key_exps for single-campaign mode
# ============================================================================

def _groups_for_campaign(campaign, df_len):
    """
    Return (groups_dict, key_exps_dict) containing ONLY the groups and
    annotations that belong to the selected campaign.
    """
    if campaign.upper() == 'PCINN':
        groups = {
            'Initial design': GROUPS['Initial design'],
            'PCINN-BO':             [i for i in GROUPS['PCINN-BO'] if i < df_len],
        }
        key_exps = KEY_EXPERIMENTS_PCINN
    else:  # GP
        groups = {
            'Initial design': GROUPS['Initial design'],
            'GP-BO stage 1':        [i for i in GROUPS['GP-BO stage 1'] if i < df_len],
            'GP-BO stage 2':        [i for i in GROUPS['GP-BO stage 2'] if i < df_len],
        }
        key_exps = KEY_EXPERIMENTS_GP
    return groups, key_exps


# ============================================================================
# OBJECTIVE FUNCTIONS
# ============================================================================

def compute_F(Mn, D, Mn_target=MN_TARGET, D_target=D_TARGET):
    """Polymer quality metric (lower = better)."""
    return np.sqrt((Mn / Mn_target - 1)**2 + (D / D_target - 1)**2)


def compute_rate(X, R2, time_min):
    """Production rate in mg/min."""
    M0 = R2 * RAFT0                       # [mol/L]
    return X * M0 * V_REACTOR * MW_MONOMER * 1000.0 / time_min


# ============================================================================
# DATA LOADING & DERIVED COLUMNS
# ============================================================================

def load_and_enrich(filepath):
    """Load Excel, compute derived BO-space variables and objectives."""
    df = pd.read_excel(filepath)

    # Validate columns
    required = ['M0', 'R0', 'I0', 'Temp', 'time', 'X', 'Mn', 'PDI']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {filepath}: {missing}")

    # Derived variables
    df['time_min'] = df['time'] / 60.0
    df['R1']       = df['R0'] / df['I0']
    df['R2']       = df['M0'] / df['R0']
    df['D']        = df['PDI']                 # alias for clarity
    df['F']        = compute_F(df['Mn'].values, df['D'].values)
    df['Rate']     = compute_rate(df['X'].values, df['R2'].values, df['time_min'].values)
    df['exp_num']  = np.arange(1, len(df) + 1)  # 1-based experiment number

    return df


# ============================================================================
# PARETO FRONT COMPUTATION
# ============================================================================

def pareto_front(F, Rate):
    """
    Find non-dominated points for bi-objective:
        minimize F, maximize Rate  ⟹  minimize F, minimize -Rate.
    Returns boolean mask of Pareto-optimal points.
    """
    n = len(F)
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_pareto[i]:
            continue
        for j in range(n):
            if i == j or not is_pareto[j]:
                continue
            # j dominates i if j is at least as good on both and strictly better on one
            if F[j] <= F[i] and Rate[j] >= Rate[i] and (F[j] < F[i] or Rate[j] > Rate[i]):
                is_pareto[i] = False
                break
    return is_pareto


def pareto_step_line(F, Rate, mask):
    """
    Build a step-line connecting Pareto-optimal points.
    Sorted by ascending F (left to right), step connects horizontally then vertically.
    """
    pf = np.column_stack([F[mask], Rate[mask]])
    pf = pf[pf[:, 0].argsort()]  # sort by F ascending

    xs, ys = [], []
    for i in range(len(pf)):
        if i > 0:
            # horizontal step to new F at previous Rate
            xs.append(pf[i, 0])
            ys.append(pf[i - 1, 1])
        xs.append(pf[i, 0])
        ys.append(pf[i, 1])
    return np.array(xs), np.array(ys)


# ============================================================================
# COLOR & STYLE CONFIGURATION
# ============================================================================

# Group colors
COLORS = {
    'Initial design': '#7f8c8d',    # gray
    'GP-BO stage 1':         '#2980b9',    # blue
    'GP-BO stage 2':         '#e67e22',    # orange
    'PCINN-BO':              '#c0392b',    # red
}

MARKERS = {
    'Initial design': 'o',
    'GP-BO stage 1':         's',
    'GP-BO stage 2':         'D',
    'PCINN-BO':              '^',
}

SIZES_MPL = {
    'Initial design': 50,
    'GP-BO stage 1':         60,
    'GP-BO stage 2':         60,
    'PCINN-BO':              80,
}


# ============================================================================
# STATIC MATPLOTLIB FIGURE
# ============================================================================

def plot_static(df_pcinn, df_gp=None, comparison_mode=False, plot_format=None):
    """
    Publication-quality Pareto front plot.
    plot_format: 'png' or 'pdf' (if None, uses PLOT_TYPE from config)
    If comparison_mode and df_gp is provided, overlays GP-BO and PCINN-BO
    Pareto fronts at matched experiment counts.
    """
    if plot_format is None:
        plot_format = PLOT_TYPE

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ---- Style setup ----
    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': 11,
        'axes.linewidth': 0.8,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.width': 0.8,
        'ytick.major.width': 0.8,
        'legend.framealpha': 0.9,
        'legend.edgecolor': '0.8',
    })

    if not comparison_mode or df_gp is None:
        # ---- Single-campaign plot (content-aware) ----
        campaign_label = 'PCINN-BO' if SELECTED_CAMPAIGN.upper() == 'PCINN' else 'GP-BO'
        groups, key_exps = _groups_for_campaign(SELECTED_CAMPAIGN, len(df_pcinn))

        fig, ax = plt.subplots(figsize=(8, 6))
        _plot_single_campaign(ax, df_pcinn, groups, key_exps,
                              title=f'{campaign_label} Campaign - Pareto Front')

    else:
        # ---- Comparison plot (side by side + overlay) ----
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        # Panel 1: GP-BO campaign
        gp_groups = {
            'Initial design': GROUPS['Initial design'],
            'GP-BO stage 1':        GROUPS['GP-BO stage 1'],
            'GP-BO stage 2':        GROUPS['GP-BO stage 2'],
        }
        _plot_single_campaign(axes[0], df_gp, gp_groups, KEY_EXPERIMENTS_GP,
                              title='GP-BO campaign')

        # Panel 2: PCINN-BO campaign
        pcinn_groups = {
            'Initial design': GROUPS['Initial design'],
            'PCINN-BO':             [i for i in GROUPS['PCINN-BO'] if i < len(df_pcinn)],
        }
        _plot_single_campaign(axes[1], df_pcinn, pcinn_groups, KEY_EXPERIMENTS_PCINN,
                              title='PCINN-BO campaign')

        # Panel 3: Pareto front convergence overlay
        _plot_convergence_overlay(axes[2], df_gp, df_pcinn)

        fig.suptitle('Bayesian Optimization Campaign Comparison',
                     fontsize=15, fontweight='bold', y=1.02)

    plt.tight_layout()

    # Save with mode-tagged filename
    tag = _mode_tag(comparison_mode)
    if plot_format in ['png', 'pdf']:
        exts = [plot_format]
    else:
        exts = ['pdf']  # safe fallback

    for ext in exts:
        path = os.path.join(OUTPUT_DIR, f'pareto_{tag}.{ext}')
        fig.savefig(path, dpi=DPI, bbox_inches='tight', facecolor='white')
        print(f"  Saved: {path}")
    plt.close()


def _plot_single_campaign(ax, df, groups, key_exps, title=''):
    """Plot one campaign's experiments and Pareto front on a given axes."""
    F_all = df['F'].values
    Rate_all = df['Rate'].values

    # Scatter by group
    for group_name, rows in groups.items():
        valid = [r for r in rows if r < len(df)]
        if not valid:
            continue
        ax.scatter(
            F_all[valid], Rate_all[valid],
            c=COLORS.get(group_name, '#333'),
            marker=MARKERS.get(group_name, 'o'),
            s=SIZES_MPL.get(group_name, 50),
            edgecolors='white', linewidths=0.5,
            label=f'{group_name} ({len(valid)})',
            zorder=3,
            alpha=0.85,
        )

    # Pareto front
    mask = pareto_front(F_all, Rate_all)
    xs, ys = pareto_step_line(F_all, Rate_all, mask)
    ax.plot(xs, ys, 'k-', linewidth=1.2, alpha=0.6, zorder=2)
    ax.scatter(F_all[mask], Rate_all[mask],
               facecolors='none', edgecolors='black', linewidths=1.5,
               s=100, zorder=4, label='Pareto front')

    # Annotate key experiments
    for row_idx, label in key_exps.items():
        if row_idx < len(df):
            ax.annotate(
                label,
                (F_all[row_idx], Rate_all[row_idx]),
                textcoords='offset points', xytext=(8, 8),
                fontsize=8.5, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='black', lw=0.8),
                bbox=dict(boxstyle='round,pad=0.3', fc='lightyellow',
                          ec='gray', alpha=0.9),
                zorder=5,
            )

    # Formatting
    ax.set_xlabel(r'$F = \sqrt{(M_n/2000 - 1)^2 + (Đ - 1)^2}$   (lower = better)',
                  fontsize=11)
    ax.set_ylabel('Production Rate [mg/min]   (higher = better)', fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
    ax.legend(fontsize=8.5, loc='upper right')
    ax.grid(True, alpha=0.2, linestyle='--')
    ax.set_xlim(left=-0.02)
    ax.set_ylim(bottom=-5)

    # Ideal region shading
    ax.axvspan(-0.02, 0.2, alpha=0.04, color='green', zorder=0)
    ax.axhspan(ax.get_ylim()[1] * 0.7, ax.get_ylim()[1] * 1.05,
               alpha=0.04, color='green', zorder=0)


def _plot_convergence_overlay(ax, df_gp, df_pcinn):
    """
    Overlay Pareto fronts at matched experiment counts to compare convergence.
    Uses COMPARE_AT_N to decide how many experiments to include at each stage.
    """
    n_gp = len(df_gp)
    n_pcinn = len(df_pcinn)

    # Always include the initial design (9 experiments) as baseline
    stages = sorted(set([9] + COMPARE_AT_N))

    cmap_gp = plt.cm.Blues
    cmap_pcinn = plt.cm.Reds

    legend_handles = []

    for i, n in enumerate(stages):
        frac = 0.4 + 0.5 * (i / max(len(stages) - 1, 1))

        # GP-BO front at N experiments
        if n <= n_gp:
            F_gp = df_gp['F'].values[:n]
            R_gp = df_gp['Rate'].values[:n]
            mask_gp = pareto_front(F_gp, R_gp)
            xs_gp, ys_gp = pareto_step_line(F_gp, R_gp, mask_gp)
            color_gp = cmap_gp(frac)
            ax.plot(xs_gp, ys_gp, '-', color=color_gp, linewidth=1.5, alpha=0.8)
            ax.scatter(F_gp[mask_gp], R_gp[mask_gp], color=color_gp,
                       marker='s', s=40, edgecolors='white', linewidths=0.4, zorder=3)
            legend_handles.append(
                Line2D([0], [0], color=color_gp, marker='s', markersize=6,
                       linestyle='-', label=f'GP-BO (N={n})')
            )

        # PCINN-BO front at N experiments (offset by initial design sharing)
        n_pcinn_at = min(n, n_pcinn)
        if n_pcinn_at > 9:  # only if we have PCINN-BO experiments beyond initial
            F_pc = df_pcinn['F'].values[:n_pcinn_at]
            R_pc = df_pcinn['Rate'].values[:n_pcinn_at]
            mask_pc = pareto_front(F_pc, R_pc)
            xs_pc, ys_pc = pareto_step_line(F_pc, R_pc, mask_pc)
            color_pc = cmap_pcinn(frac)
            ax.plot(xs_pc, ys_pc, '--', color=color_pc, linewidth=1.5, alpha=0.8)
            ax.scatter(F_pc[mask_pc], R_pc[mask_pc], color=color_pc,
                       marker='^', s=40, edgecolors='white', linewidths=0.4, zorder=3)
            legend_handles.append(
                Line2D([0], [0], color=color_pc, marker='^', markersize=6,
                       linestyle='--', label=f'PCINN-BO (N={n_pcinn_at})')
            )

    # Baseline: initial design front
    F_init = df_gp['F'].values[:9]
    R_init = df_gp['Rate'].values[:9]
    mask_init = pareto_front(F_init, R_init)
    xs_init, ys_init = pareto_step_line(F_init, R_init, mask_init)
    ax.plot(xs_init, ys_init, ':', color='gray', linewidth=1.5, alpha=0.7)
    ax.scatter(F_init[mask_init], R_init[mask_init], color='gray',
               marker='o', s=30, edgecolors='white', linewidths=0.4, zorder=3)
    legend_handles.insert(0,
        Line2D([0], [0], color='gray', marker='o', markersize=5,
               linestyle=':', label='Initial (N=9)')
    )

    ax.set_xlabel(r'$F$   (lower = better)', fontsize=11)
    ax.set_ylabel('Rate [mg/min]   (higher = better)', fontsize=11)
    ax.set_title('Pareto Front Convergence', fontsize=12, fontweight='bold', pad=10)
    ax.legend(handles=legend_handles, fontsize=7.5, loc='upper right', ncol=1)
    ax.grid(True, alpha=0.2, linestyle='--')
    ax.set_xlim(left=-0.02)
    ax.set_ylim(bottom=-5)

    # Arrow showing ideal direction
    ax.annotate('', xy=(0.05, ax.get_ylim()[1] * 0.9),
                xytext=(0.4, ax.get_ylim()[1] * 0.5),
                arrowprops=dict(arrowstyle='->', color='green', lw=1.5, alpha=0.4))
    ax.text(0.15, ax.get_ylim()[1] * 0.75, 'Ideal\ndirection',
            fontsize=8, color='green', alpha=0.5, ha='center', style='italic')


# ============================================================================
# INTERACTIVE PLOTLY FIGURE
# ============================================================================

def plot_interactive(df_pcinn, df_gp=None, comparison_mode=False):
    """
    Interactive Plotly scatter with hover info for every experiment (HTML).
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    fig = go.Figure()

    if comparison_mode and df_gp is not None:
        # Plot GP-BO data
        _add_plotly_campaign(fig, df_gp, campaign_name='GP-BO',
                             groups={
                                 'Initial design': GROUPS['Initial design'],
                                 'GP-BO stage 1': GROUPS['GP-BO stage 1'],
                                 'GP-BO stage 2': GROUPS['GP-BO stage 2'],
                             },
                             key_exps=KEY_EXPERIMENTS_GP)

        # Plot PCINN-BO data (only new experiments, skip initial since shared)
        pcinn_new_rows = [i for i in GROUPS['PCINN-BO'] if i < len(df_pcinn)]
        if pcinn_new_rows:
            _add_plotly_campaign(fig, df_pcinn, campaign_name='PCINN-BO',
                                 groups={
                                     'PCINN-BO': pcinn_new_rows,
                                 },
                                 key_exps=KEY_EXPERIMENTS_PCINN)

        # Pareto fronts for both
        _add_plotly_pareto(fig, df_gp['F'].values, df_gp['Rate'].values,
                           name='GP-BO Pareto', color='rgba(41,128,185,0.5)',
                           dash='solid')
        _add_plotly_pareto(fig, df_pcinn['F'].values, df_pcinn['Rate'].values,
                           name='PCINN-BO Pareto', color='rgba(192,57,43,0.5)',
                           dash='dash')

        title_text = 'RAFT BO Campaign Comparison - GP-BO vs PCINN-BO'
    else:
        # ---- Single campaign (content-aware) ----
        groups, key_exps = _groups_for_campaign(SELECTED_CAMPAIGN, len(df_pcinn))
        campaign_label = 'PCINN-BO' if SELECTED_CAMPAIGN.upper() == 'PCINN' else 'GP-BO'

        _add_plotly_campaign(fig, df_pcinn, campaign_name='',
                             groups=groups,
                             key_exps=key_exps)
        _add_plotly_pareto(fig, df_pcinn['F'].values, df_pcinn['Rate'].values,
                           name='Pareto Front', color='rgba(0,0,0,0.4)', dash='solid')
        title_text = f'{campaign_label} - Pareto Front (F vs Rate)'

    fig.update_layout(
        title=dict(text=title_text, font=dict(size=16)),
        xaxis_title=dict(text='F = √((Mn/2000 − 1)² + (Đ − 1)²)   [lower = better]',
                         font=dict(size=13)),
        yaxis_title=dict(text='Production Rate [mg/min]   [higher = better]',
                         font=dict(size=13)),
        template='plotly_white',
        hovermode='closest',
        legend=dict(
            font=dict(size=10),
            bgcolor='rgba(255,255,255,0.85)',
            bordercolor='lightgray',
            borderwidth=1,
        ),
        width=950,
        height=650,
        margin=dict(l=70, r=30, t=60, b=70),
    )

    # Save with mode-tagged filename
    tag = _mode_tag(comparison_mode)
    path = os.path.join(OUTPUT_DIR, f'pareto_{tag}.html')
    fig.write_html(path, include_plotlyjs='cdn')
    print(f"  Saved: {path}")
    return fig


def _add_plotly_campaign(fig, df, campaign_name, groups, key_exps):
    """Add scatter traces for each group in a campaign."""
    plotly_colors = {
        'Initial design': '#7f8c8d',
        'GP-BO stage 1':         '#2980b9',
        'GP-BO stage 2':         '#e67e22',
        'PCINN-BO':              '#c0392b',
    }
    plotly_symbols = {
        'Initial design': 'circle',
        'GP-BO stage 1':         'square',
        'GP-BO stage 2':         'diamond',
        'PCINN-BO':              'triangle-up',
    }

    for group_name, rows in groups.items():
        valid = [r for r in rows if r < len(df)]
        if not valid:
            continue

        sub = df.iloc[valid]
        hover_texts = []
        for _, row in sub.iterrows():
            hover_texts.append(
                f"<b>Exp #{int(row['exp_num'])}</b><br>"
                f"time = {row['time_min']:.2f} min<br>"
                f"R1 = {row['R1']:.3f}<br>"
                f"R2 = {row['R2']:.2f}<br>"
                f"Mn = {row['Mn']:.0f} g/mol<br>"
                f"Đ = {row['D']:.3f}<br>"
                f"X = {row['X']:.4f}<br>"
                f"<b>F = {row['F']:.4f}</b><br>"
                f"<b>Rate = {row['Rate']:.1f} mg/min</b>"
            )

        prefix = f'{campaign_name}: ' if campaign_name else ''
        fig.add_trace(go.Scatter(
            x=sub['F'].values,
            y=sub['Rate'].values,
            mode='markers',
            marker=dict(
                color=plotly_colors.get(group_name, '#333'),
                symbol=plotly_symbols.get(group_name, 'circle'),
                size=9,
                line=dict(width=0.5, color='white'),
            ),
            name=f'{prefix}{group_name} ({len(valid)})',
            text=hover_texts,
            hoverinfo='text',
        ))

    # Annotate key experiments
    for row_idx, label in key_exps.items():
        if row_idx < len(df):
            row = df.iloc[row_idx]
            fig.add_annotation(
                x=row['F'], y=row['Rate'],
                text=label,
                showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=1.5,
                ax=30, ay=-30,
                font=dict(size=10, color='black'),
                bgcolor='lightyellow',
                bordercolor='gray', borderwidth=1,
            )


def _add_plotly_pareto(fig, F, Rate, name, color, dash):
    """Add Pareto step-line trace."""
    mask = pareto_front(F, Rate)
    xs, ys = pareto_step_line(F, Rate, mask)
    fig.add_trace(go.Scatter(
        x=xs, y=ys,
        mode='lines',
        line=dict(color=color, width=2, dash=dash),
        name=name,
        hoverinfo='skip',
    ))


# ============================================================================
# SUMMARY TABLE
# ============================================================================

def print_summary(df, label=''):
    """Print key statistics for a dataset."""
    F = df['F'].values
    Rate = df['Rate'].values
    mask = pareto_front(F, Rate)

    print(f"\n{'=' * 60}")
    print(f"  {label} - {len(df)} experiments")
    print(f"{'=' * 60}")
    print(f"  Best F:    {F.min():.4f}  (exp #{df.iloc[F.argmin()]['exp_num']:.0f})")
    print(f"  Best Rate: {Rate.max():.1f} mg/min  (exp #{df.iloc[Rate.argmax()]['exp_num']:.0f})")
    print(f"  Pareto-optimal points: {mask.sum()}")

    print(f"\n  Pareto front experiments:")
    pf_df = df[mask].sort_values('F')
    for _, row in pf_df.iterrows():
        print(f"    Exp #{int(row['exp_num']):>3}:  F={row['F']:.4f}  "
              f"Rate={row['Rate']:.1f} mg/min  "
              f"(t={row['time_min']:.2f}, R1={row['R1']:.2f}, R2={row['R2']:.1f}, "
              f"Mn={row['Mn']:.0f}, Đ={row['D']:.3f}, X={row['X']:.3f})")


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 60)
    print("  RAFT BO - Pareto Front Visualization")
    print("=" * 60)
    print(f"  Plot type selected: {PLOT_TYPE.upper()}")
    print("=" * 60)

    # ----------------------------------------------------------------------
    # Load data according to mode
    # ----------------------------------------------------------------------
    df_pcinn = None
    df_gp = None
    comparison = COMPARISON_MODE

    if comparison:
        # --- Comparison Mode: load BOTH files ---
        if os.path.exists(PCINN_BO_FILE):
            df_pcinn = load_and_enrich(PCINN_BO_FILE)
            print(f"  Loaded PCINN-BO: {len(df_pcinn)} experiments from {PCINN_BO_FILE}")
        else:
            print(f"  [WARN] PCINN-BO file not found: {PCINN_BO_FILE}")

        if os.path.exists(GP_BO_FILE):
            df_gp = load_and_enrich(GP_BO_FILE)
            print(f"  Loaded GP-BO:    {len(df_gp)} experiments from {GP_BO_FILE}")
        else:
            print(f"  [WARN] GP-BO file not found: {GP_BO_FILE}")

        if df_pcinn is None or df_gp is None:
            print("  [ERROR] Both files are required for comparison mode. Exiting.")
            return

    else:
        # --- Single Campaign Mode: load only the selected file ---
        if SELECTED_CAMPAIGN.upper() == 'PCINN':
            if os.path.exists(PCINN_BO_FILE):
                df_pcinn = load_and_enrich(PCINN_BO_FILE)
                print(f"  Loaded PCINN-BO: {len(df_pcinn)} experiments from {PCINN_BO_FILE}")
            else:
                print(f"  [ERROR] PCINN-BO file not found: {PCINN_BO_FILE}")
                return
            df_gp = None

        elif SELECTED_CAMPAIGN.upper() == 'GP':
            if os.path.exists(GP_BO_FILE):
                df_gp = load_and_enrich(GP_BO_FILE)
                print(f"  Loaded GP-BO:    {len(df_gp)} experiments from {GP_BO_FILE}")
                # For single mode, we treat GP as the main campaign
                df_pcinn = df_gp
                df_gp = None
            else:
                print(f"  [ERROR] GP-BO file not found: {GP_BO_FILE}")
                return
        else:
            print(f"  [ERROR] Invalid SELECTED_CAMPAIGN '{SELECTED_CAMPAIGN}'. Use 'PCINN' or 'GP'.")
            return

    # Summary
    if comparison:
        if df_gp is not None:
            print_summary(df_gp, 'GP-BO')
        if df_pcinn is not None:
            print_summary(df_pcinn, 'PCINN-BO')
    else:
        # Single campaign mode
        campaign_name = 'PCINN-BO' if SELECTED_CAMPAIGN.upper() == 'PCINN' else 'GP-BO'
        print_summary(df_pcinn, f'{campaign_name} (Single Campaign)')

    # Generate ONLY the requested plot type
    print(f"\nGenerating {PLOT_TYPE} plot...")

    # Generate the plot
    if PLOT_TYPE in ['png', 'pdf']:
        plot_static(df_pcinn, df_gp, comparison_mode=comparison, plot_format=PLOT_TYPE)
    elif PLOT_TYPE == 'html':
        plot_interactive(df_pcinn, df_gp, comparison_mode=comparison)
    else:
        print(f"  [WARN] Unknown PLOT_TYPE '{PLOT_TYPE}'. Falling back to pdf.")
        plot_static(df_pcinn, df_gp, comparison_mode=comparison, plot_format='pdf')

    print(f"\nAll outputs saved to: {OUTPUT_DIR}/")
    print("Done!")


if __name__ == '__main__':
    main()