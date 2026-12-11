import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, Normalize

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Liberation Serif'], 'mathtext.fontset': 'stix',
    'font.size': 9, 'axes.linewidth': 0.8, 'axes.edgecolor': '#333333',
    'xtick.major.width': 0.8, 'ytick.major.width': 0.8, 'xtick.color': '#333333', 'ytick.color': '#333333',
    'axes.labelcolor': '#1a1a1a', 'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.04})

INK, INK2 = '#1a1a1a', '#555555'

DIV = LinearSegmentedColormap.from_list('pg', ['#D6517A', '#EE9DB5', '#FADDE6', '#F7F7F7', '#E2EFCF', '#B5D681', '#6E9F2C'])
SEQ_G = LinearSegmentedColormap.from_list('g', ['#F7F7F7', '#E2EFCF', '#B5D681', '#86B94A', '#5A8C24'])
SEQ_P = LinearSegmentedColormap.from_list('p', ['#F7F7F7', '#FADDE6', '#F2AFC3', '#E37C9D', '#C9466F'])

BAR = {'blue': ('#AFC3E2', '#5B7DB8'), 'blue2': ('#D3DEEF', '#7F9ACB'), 'purple': ('#CDB9DE', '#8D67B0'),
       'purple2': ('#E4D8EE', '#A98BC4'), 'red': ('#F3A8A8', '#D65C5C'), 'gray': ('#DADADA', '#8A8A8A'),
       'green': ('#C9E1A6', '#6E9F2C'), 'orange': ('#F8C9A4', '#E07B39')}
HIL = '#C0405E'

def sgn(v, d=3):
    s = f'{v:+.{d}f}'
    return s.replace('-', '\u2212')

def text_color(rgba):
    r, g, b = rgba[:3]
    return 'white' if (0.299 * r + 0.587 * g + 0.114 * b) < 0.55 else INK

def heat(ax, M, rows, cols, cmap, norm, fmt='{:+.3f}', fs=7.5, stars=None, gap=2.0, ylab_fs=8, xlab_fs=8, xrot=0):
    M = np.asarray(M, float)
    ax.pcolormesh(np.arange(M.shape[1] + 1), np.arange(M.shape[0] + 1), np.ma.masked_invalid(M), cmap=cmap, norm=norm,
                  edgecolors='white', linewidth=gap)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isnan(v): continue
            s = fmt.format(v) if not callable(fmt) else fmt(v, i, j)
            if stars is not None and stars[i][j]: s += '$^{\\bigstar}$'
            ax.text(j + 0.5, i + 0.5, s, ha='center', va='center', fontsize=fs, color=text_color(cmap(norm(v))))
    ax.set_xlim(0, M.shape[1]); ax.set_ylim(M.shape[0], 0)
    ax.set_xticks(np.arange(M.shape[1]) + 0.5); ax.set_xticklabels(cols, fontsize=xlab_fs, rotation=xrot,
                                                                   ha='right' if xrot else 'center', rotation_mode='anchor')
    ax.set_yticks(np.arange(M.shape[0]) + 0.5); ax.set_yticklabels(rows, fontsize=ylab_fs)
    ax.tick_params(length=0, pad=3)
    for s in ax.spines.values(): s.set_visible(False)

def cbar(fig, mappable_ax_pos, cmap, norm, label, ticks=None, fmt=None):
    cax = fig.add_axes(mappable_ax_pos)
    cb = matplotlib.colorbar.ColorbarBase(cax, cmap=cmap, norm=norm, ticks=ticks, format=fmt)
    cb.outline.set_visible(False); cax.tick_params(length=0, labelsize=7.5)
    cax.set_title(label, fontsize=8, loc='left', pad=4)
    return cb

def clean(ax, grid=True):
    for s in ['top', 'right']: ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis='y', color='#E5E5E5', lw=0.6, ls='--'); ax.set_axisbelow(True)

def bracket(ax, x1, x2, y, text, h=0.015, fs=8.5, color=INK):
    ax.plot([x1, x1, x2, x2], [y - h, y, y, y - h], color=color, lw=1.0)
    ax.text((x1 + x2) / 2, y + h * 0.6, text, ha='center', va='bottom', fontsize=fs, color=color)

def radial(ax, values, labels, colors, highlight=None, rmax=None, inner=0.30, label_fmt='{:.3f}', center='', ticks=None,
           span=310, gap_start=5):
    ax.set_theta_zero_location('N'); ax.set_theta_direction(-1)
    n = len(values); rmax = rmax or max(values)
    w = span / n
    cdeg = gap_start + w / 2 + np.arange(n) * w
    scale = lambda v: inner + (0.70 - inner) * v / rmax
    tt = np.linspace(0, 2 * np.pi, 400)
    for t in (ticks or []):
        ax.plot(tt, [scale(t)] * 400, color='#E2E2E2', lw=0.6, zorder=0)
    def rot(deg):
        phi = 90 - deg
        phi = (phi + 180) % 360 - 180
        return (phi, 'left') if -90 <= phi <= 90 else (phi + 180, 'right')
    for k, (c, v, col) in enumerate(zip(cdeg, values, colors)):
        t = np.deg2rad(c)
        ax.bar(t, scale(v) - inner, width=np.deg2rad(w) * 0.82, bottom=inner, color=col, edgecolor='white', lw=0.6, zorder=2)
        r, ha = rot(c)
        hl = (k == highlight)
        ax.text(t, scale(v) + 0.035, label_fmt.format(v), rotation=r, rotation_mode='anchor', ha=ha, va='center',
                fontsize=7.2, color=HIL if hl else INK2, fontweight='bold' if hl else 'normal', clip_on=False)
        ax.text(t, 0.94, labels[k], rotation=r, rotation_mode='anchor', ha=ha, va='center', fontsize=7.8,
                color=HIL if hl else INK, fontweight='bold' if hl else 'normal', clip_on=False)
    g = np.deg2rad(gap_start - (360 - span) / 2)
    ax.plot([g, g], [inner, scale(max(ticks or [rmax]))], color='#9A9A9A', lw=0.6)
    for t in (ticks or []):
        ax.text(g, scale(t), f'{t:g}', ha='right', va='center', fontsize=6.4, color=INK2, rotation=0)
    ax.plot(tt, [inner] * 400, color='#333333', lw=0.8, zorder=3)
    ax.text(0, 0, center, ha='center', va='center', fontsize=8.3, color=INK, zorder=4)
    ax.set_ylim(0, 1.0); ax.set_axis_off()
