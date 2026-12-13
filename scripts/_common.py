import os
import sys
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
FIG = ROOT / 'figures'
DATA = ROOT / 'data'
CACHE = ROOT / 'cache'          # regenerable intermediates, git-ignored
for d in (FIG, DATA, CACHE):
    d.mkdir(exist_ok=True)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

C1, C2, C3 = '#257de0', '#f47230', '#00b894'
INK, GRID = '#333333', '#dddddd'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#888', 'axes.labelcolor': INK,
                     'xtick.color': INK, 'ytick.color': INK,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.dpi': 200, 'savefig.bbox': 'tight'})
