#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.14"
# dependencies = [
#   "matplotlib==3.11.2",
#   "numpy==2.5.5",
# ]
# ///
"""Plot the conditional fit paths and profile likelihoods for the bounded Gaussian example."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.switch_backend('Agg')
ROOT = Path(__file__).parent
data = json.loads((ROOT / 'data.json').read_text())
lower, upper = data['background_bounds']
center, slope, width = (
    data['background_center'],
    data['background_slope'],
    data['background_width'],
)
signal_color, affine_color = '#6d28d9', '#0e7490'
ink, muted, grid = '#0f172a', '#475569', '#e2e8f0'
level = 0.5

plt.rcParams.update(
    {
        'figure.facecolor': '#f8fafc',
        'axes.facecolor': '#ffffff',
        'axes.labelcolor': ink,
        'axes.edgecolor': '#cbd5e1',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'xtick.color': muted,
        'ytick.color': muted,
        'font.size': 10,
        'text.color': ink,
    }
)
figure = plt.figure(figsize=(12, 7), layout='constrained')
figure.get_layout_engine().set(w_pad=0.12, h_pad=0.09)
layout = figure.add_gridspec(2, 2, width_ratios=(1.13, 1))
landscape = figure.add_subplot(layout[:, 0])
signal = figure.add_subplot(layout[0, 1])
observable = figure.add_subplot(layout[1, 1])
figure.suptitle('Profile likelihood with a bounded background', fontsize=20, fontweight='bold')
figure.supxlabel('Gaussian toy model  ·  Nuisance parameters refit at every target', color=muted)

s, b = np.meshgrid(np.linspace(-1.55, 1.55, 300), np.linspace(-0.35, 1.25, 240))
nll = 0.5 * (s**2 + ((b - center - slope * s) / width) ** 2)
levels = [0.125, 0.5, 1.0, 2.0, 3.5, 5.0]
landscape.contourf(s, b, nll, levels=[0, *levels], cmap='Blues', alpha=0.34, extend='max')
landscape.contour(s, b, nll, levels=levels, colors='#94a3b8', linewidths=0.7, alpha=0.85)
for start, end in [(-0.35, lower), (upper, 1.25)]:
    landscape.axhspan(start, end, color='#f1f5f9', alpha=0.85, zorder=2)
landscape.axhline(lower, color=muted, linewidth=1, linestyle='--', zorder=3)
landscape.axhline(
    upper, color=muted, linewidth=1, linestyle='--', zorder=3, label='Background limits'
)
landscape.text(
    -1.45, 1.11, 'Outside the allowed background range', color=muted, fontsize=9, zorder=4
)
for series, color, label, style in [
    ('signal', signal_color, 'Fixed signal', '-'),
    ('observable', affine_color, 'Fixed affine observable', ':'),
]:
    points = np.asarray([point['parameters'] for point in data[series]])
    landscape.plot(*points.T, color=color, linewidth=2.6, linestyle=style, label=label, zorder=5)
landscape.scatter(
    *data['fit'],
    s=125,
    marker='*',
    color=ink,
    edgecolor='white',
    linewidth=0.9,
    label='Reference fit',
    zorder=6,
)
landscape.set(
    title='Conditional fits in parameter space',
    xlabel='Signal',
    ylabel='Background (nuisance)',
    xlim=(-1.55, 1.55),
    ylim=(-0.35, 1.25),
)
entries, labels = landscape.get_legend_handles_labels()
order = [1, 2, 3, 0]
landscape.legend(
    [entries[i] for i in order],
    [labels[i] for i in order],
    loc='lower right',
    fontsize=9,
    framealpha=0.95,
)


def draw_profile(axis, series, color, variance, title, xlabel):
    points = data[series]
    target = np.asarray([point['target'] for point in points])
    delta = np.asarray([point['delta_nll'] for point in points])

    axis.set_axisbelow(True)
    axis.grid(axis='y', color=grid, linewidth=0.8)
    axis.axhline(level, color='#94a3b8', linestyle=':', linewidth=1.1)
    axis.plot(target, delta, color=color, linewidth=2.5, label='Bounded profile')
    axis.plot(
        target,
        target**2 / (2 * variance),
        '--',
        color=muted,
        linewidth=1.3,
        label='Local quadratic',
    )
    for side in (target <= 0.0, target >= 0.0):
        indices = np.flatnonzero(side)
        if target[indices[0]] < 0:
            indices = indices[::-1]
        bracket = np.flatnonzero(delta[indices] >= level)
        if bracket.size and bracket[0] > 0:
            i = bracket[0]
            pair = indices[i - 1 : i + 1]
            crossing = np.interp(level, delta[pair], target[pair])
            axis.scatter(crossing, level, color=color, edgecolor='white', s=33, zorder=5)

    axis.set(
        title=title,
        xlabel=xlabel,
        ylabel='Δ NLL',
        xlim=(target.min(), target.max()),
        ylim=(0, 2.1),
        yticks=[0, level, 1, 1.5, 2],
    )


draw_profile(signal, 'signal', signal_color, 1.0, 'Fixed signal', 'Signal target')
signal.legend(loc='upper center', ncols=2, fontsize=8, framealpha=0.95)
draw_profile(
    observable,
    'observable',
    affine_color,
    data['affine_variance'],
    'Fixed affine observable',
    f'Signal − {data["affine_factor"]:.2f} × (background − {center:.2f})',
)

output = ROOT / 'profile_likelihood.png'
figure.savefig(output, dpi=180)
print(f'wrote {output}')
