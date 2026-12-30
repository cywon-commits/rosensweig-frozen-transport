"""Common style of all figures of the paper (one place for font, size, colour, panel labels)."""
import pathlib, sys
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parents[1]; DATA = ROOT / 'data'; CACHE = ROOT / 'cache'
sys.path.insert(0, str(ROOT / 'src'))
mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.titlesize": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.0, "lines.markersize": 4, "mathtext.fontset": "stix", "font.family": "STIXGeneral",
                     "xtick.direction": "in", "ytick.direction": "in", "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False, "savefig.dpi": 600})
COLW, TEXTW = 3.375, 7.0
A_LAT = 4 * np.pi / np.sqrt(3)
# one colour per object, the same in every figure (Okabe-Ito)
REM, IND, MIX, INK, GREY = '#D55E00', '#0072B2', '#009E73', '#222222', '#7A7A7A'
LENS_COL = {0: '#0072B2', 60: '#E69F00', 120: '#882255'}       # the three lenses and their loops
FILL = '#9FC3DD'                                                # region with two minima


def label(ax, s, dx=-0.19, dy=1.03):
    ax.text(dx, dy, f'({s})', transform=ax.transAxes, fontsize=8, va='bottom', ha='left')


def save(fig, name):
    fig.savefig(HERE / f'{name}.pdf'); (CACHE / 'paper_png').mkdir(parents=True, exist_ok=True); fig.savefig(CACHE / 'paper_png' / f'{name}.png', dpi=300); plt.close(fig)
