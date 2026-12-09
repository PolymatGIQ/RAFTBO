"""Shared figure style: one fixed color and marker per model.

Colors follow the model, never its rank. Markers are a second encoding, so color
never carries the identity of a model alone.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

STYLE = {
    'PCINN':      dict(color='#2a78d6', marker='o'),
    'NN':         dict(color='#eb6834', marker='s'),
    'GP-out':     dict(color='#1baf7a', marker='^'),
    'GP-obj':     dict(color='#eda100', marker='v'),
    'Analytical': dict(color='#008300', marker='P'),
    'Random':     dict(color='#8a8a85', marker='x'),
}
INK, MUTED, GRID = '#1f1f1e', '#6b6b66', '#e4e4e0'


def setup():
    plt.rcParams.update({
        'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
        'xtick.color': MUTED, 'ytick.color': MUTED, 'text.color': INK,
        'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
        'axes.spines.top': False, 'axes.spines.right': False,
        'legend.frameon': False, 'lines.linewidth': 2, 'lines.markersize': 5,
        'savefig.dpi': 300, 'savefig.bbox': 'tight',
    })
