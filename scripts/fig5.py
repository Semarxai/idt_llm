"""Figure 5: effect of the three pairing controls. Writes figures/fig5_controls.png and .pdf"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1] / 'src'))
from paths import *
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
BLUE = '#2A78D6'; ORANGE = '#EB6834'; BG = '#FCFCFB'; MUT = '#4d4d4d'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'figure.facecolor': BG, 'axes.facecolor': BG,
    'axes.edgecolor': '#cfcfcf', 'xtick.color': MUT, 'ytick.color': MUT, 'axes.spines.top': False, 'axes.spines.right': False})
d = pd.concat([pd.read_csv(CONTRIB / 'c1_controls.csv'), pd.read_csv(CONTRIB / 'c2_controls.csv')], ignore_index=True)
g = d.set_index(['record', 'side', 'cell'])
ORDER = [(r, s) for r in ('claude_90b6161d', 'claude_3df4ba21', 'claude_9c24efbd', 'C2_pooled_k3', 'C2_pooled_k2') for s in ('model', 'user')]
CELLS = [('C1_compat_nonadj', 'Control C  same state, non-adjacent', '^', .35), ('C2_lengthA', 'Control A  length-matched', 's', .65), ('C3_dissimB', 'Control B  length-matched + dissimilar', 'D', 1)]
col = lambda s: ORANGE if s == 'model' else BLUE
who = {'model': 'model acting', 'user': 'human acting'}
lab = lambda r, s: (f'C2  pooled  k = {r[-1]}' if r.startswith('C2') else f'C1  {r[7:]}') + f'   ·   {who[s]}'
tick = lambda r, s: (f'k = {r[-1]}' if r.startswith('C2') else r[7:10]) + ('\nmod' if s == 'model' else '\nhum')

fig = plt.figure(figsize=(12.9, 7.9))
gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.23], hspace=.5, wspace=.33, left=.235, right=.98, top=.9, bottom=.09)
ax = fig.add_subplot(gs[:, 0])
for i, (r, s) in enumerate(ORDER):
    o = g.loc[(r, s, 'C0_observed'), 'eps_median']
    ax.plot([0, o], [-i+.45, -i+.45], color='#dcdcd8', lw=1.4, zorder=1); ax.plot(o, -i+.45, 'o', ms=10, color=col(s), zorder=5)
    for j, (c, _, m, _a) in enumerate(CELLS):
        x = g.loc[(r, s, c)]; y = -i+.22-.22*j
        ax.plot([x.eps_lo, x.eps_hi], [y, y], color=col(s), lw=4.5, alpha=.4, solid_capstyle='butt', zorder=2)
        ax.plot(x.eps_median, y, m, ms=8, mfc='white', mec=col(s), mew=1.9, zorder=4)
ax.axvline(0, color='#4d4d4d', lw=1.2); ax.set_yticks([-i for i in range(10)]); ax.set_yticklabels([lab(*k) for k in ORDER], fontsize=10.5); ax.tick_params(axis='y', length=0)
ax.set_ylim(-11.6, .9); ax.set_xlim(-.03, .43); ax.set_xlabel('ε̂'); ax.grid(axis='x', color='#dcdcd8', lw=.9); ax.set_axisbelow(True); ax.spines['left'].set_visible(False)
ax.set_title('a   ε̂ when the adjacency is broken', loc='left', fontsize=12.5, fontweight='bold', pad=20); ax.text(0, 1.012, 'bars: 100-replicate interval', transform=ax.transAxes, fontsize=10, color=MUT)
ax.legend(handles=[Line2D([], [], marker='o', ls='', ms=10, color=MUT, label='observed')]+[Line2D([], [], marker=m, ls='', ms=8, mfc='white', mec=MUT, mew=1.9, label=t) for _, t, m, _a in CELLS],
          loc='lower left', frameon=False, fontsize=10, handletextpad=.4, borderaxespad=0)

def bars(ax, f, title, ylabel):
    for j, (c, _, _m, a) in enumerate(CELLS):
        ax.bar([i+(j-1)*.26 for i in range(10)], [f(r, s, c) for r, s in ORDER], width=.26, color=[col(s) for _, s in ORDER], alpha=a, linewidth=0)
    ax.set_xticks(range(10)); ax.set_yticks(range(0, 101, 25)); ax.set_ylabel(ylabel, fontsize=11); ax.grid(axis='y', color='#dcdcd8', lw=.9); ax.set_axisbelow(True); ax.set_ylim(0, 112); ax.set_xlim(-.9, 9.9)
    ax.set_title(title, loc='left', fontsize=12.5, fontweight='bold', pad=20); ax.text(0, 1.03, 'pale → solid:  Control C, A, B', transform=ax.transAxes, fontsize=10, color=MUT)
red = lambda r, s, c: 100*(1-g.loc[(r, s, c), 'eps_median']/g.loc[(r, s, 'C0_observed'), 'eps_median'])
ax2 = fig.add_subplot(gs[0, 1]); bars(ax2, red, 'b   How much contribution is removed', 'reduction from the\nobserved value  (%)'); ax2.set_xticklabels([])
ax2.axhline(100, ls='--', color=MUT, lw=1.2); ax2.text(9.8, 102, 'all of it', ha='right', color=MUT)
ax3 = fig.add_subplot(gs[1, 1]); bars(ax3, lambda r, s, c: 100*g.loc[(r, s, c), 'rep_clear_rate'], 'c   Residual that still clears', 'replicates still clearing\nout of 100'); ax3.set_xticklabels([tick(*k) for k in ORDER])
for e in ('png', 'pdf'): fig.savefig(str(FIGURES / f'fig5_controls.{e}'), dpi=200, facecolor=BG)
for c, t, _m, _a in CELLS: print(t[:9], 'median reduction %.1f%%' % np.median([red(r, s, c) for r, s in ORDER]))
v = [red(r, s, c) for r, s in ORDER for c, *_ in CELLS]; print('range over cells %.0f%% to %.0f%%' % (min(v), max(v)))
