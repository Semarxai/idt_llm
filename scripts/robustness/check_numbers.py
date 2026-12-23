"""Recomputes the reported numbers of the robustness analyses from results/robustness/.
usage: python check_numbers.py      (needs pandas, numpy, scipy)"""
import os
import numpy as np, pandas as pd
from scipy import stats
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'results', 'robustness', ''); rd = lambda f: pd.read_csv(D+f)
def sec(t): print('\n== '+t)
def cell(r): return f"{100*r:.1f}%"
sec('Simulated faults: windows that signal (JSD, Omega)')
for f, W in (('faults_c1_summary.csv', 50), ('faults_c1_summary.csv', 20), ('faults_c2_summary.csv', 10)):
    d = rd(f); d = d[d.W == W]
    for _, r in d.iterrows(): print(f[7:9], W, r.fault, r['size'], int(r.windows), cell(r.jsd_windows_signal), cell(r.omega_windows_signal), 'ratio to bound JSD %.2f Omega %.2f' % (r.jsd_over_bound, r.omega_over_bound))
w = rd('faults_c2_windows.csv'); g = w.groupby(['W', 'fault', 'size'])[['omega_signal', 'jsd_signal']].mean().reset_index(); s = rd('faults_c2_summary.csv').merge(g, on=['W', 'fault', 'size'])
print('C2 summary equals window file:', np.allclose(s.jsd_windows_signal, s.jsd_signal, atol=1e-4) and np.allclose(s.omega_windows_signal, s.omega_signal, atol=1e-4), '| signals recomputed from values:', bool(((w.omega.abs() > w.omega_bound+1e-9) == (w.omega_signal == 1)).mean() > .9999 and ((w.jsd > w.jsd_bound+2e-6) == (w.jsd_signal == 1)).mean() > .999))
sec('Undamaged logs: largest share of the bound used, and signals')
for c in ('c1', 'c2', 'c3'):
    d = rd(f'undamaged_{c}.csv')
    for W, x in d.groupby('W'): print(c, W, 'streams', len(x), 'windows', int(x.readings.sum()), 'max JSD %.2f Omega %.2f' % (x.jsd_ratio.max(), x.omega_ratio.max()), 'signals', int(x.jsd_signals.sum()), int(x.omega_signals.sum()), '| mean JSD share %.2f' % (np.average(x.mean_jsd*W, weights=x.readings)))
sec('Encoders: declared settings and symbol settings'); d = rd('encoder_summary.csv'); print(d[['encoder', 'config', 'both_clear', 'negative', 'median', 'ci_low', 'ci_high', 'sign_p', 'holm_within_encoder', 'median_eps_model_acts', 'median_eps_human_acts']].round(5).to_string(index=False)); print(rd('encoder_strata.csv').to_string(index=False))
sec('C1: 50 starting points, recomputed from the per-conversation files')
def table(d):
    w = d.pivot(index='record', columns='side', values='clear').astype(bool); e = d.pivot(index='record', columns='side', values='eps'); return w, e.model-e.user
O = None; base = None
for n in ('minilm256', 'minilm_full', 'nomic'):
    d = rd(f'starts_{n}.csv'); R = []
    for s, x in d.groupby('start'):
        w, G = table(x); b = w.index[w.model & w.user]; R.append((len(b), (G[b] < 0).sum(), G[b].median()))
        if s == 0:
            if n == 'minilm256': O, base = b, G
            else:
                c = (G-base)[O]; k = (w.model & w.user)[O]; print(n, 'paired change on the original', len(O), 'median %.4f' % c.median(), 'Wilcoxon p %.3f' % stats.wilcoxon(c).pvalue, 'still clear', int(k.sum()), 'inconclusive', int((~k).sum()))
    R = pd.DataFrame(R, columns=['n', 'neg', 'med']); print(n, 'starts', len(R), 'negative medians', int((R.med < 0).sum()), 'median gap 5/50/95%%: %.3f %.3f %.3f' % tuple(R.med.quantile([.05, .5, .95])), 'both clear 5/50/95%%: %.0f %.0f %.0f' % tuple(R.n.quantile([.05, .5, .95])), 'share negative %.2f' % (R.neg/R.n).median(), 'sign test p<0.05 in', sum(stats.binomtest(int(a), int(b)).pvalue < .05 for b, a in zip(R.n, R.neg)))
sec('C3: 5 starting points'); d = rd('starts_c3.csv'); d['clear'] = d.clear & ~d.saturated
for s, x in d.groupby('start'): w, G = table(x); b = w.index[w.model & w.user]; k = int((G[b] < 0).sum()); print(s, int(w.model.sum()), int(w.user.sum()), len(b), k, '%.1f%%' % (100*k/len(b)), 'median %.3f' % G[b].median(), 'p %.2f' % stats.binomtest(k, len(b)).pvalue)
sec('WildChat: counts'); print(rd('wildchat_1M_selection.csv').to_string(index=False)); print(rd('wildchat_selection.csv').to_string(index=False)); sm = rd('wildchat_sample.csv'); print('sample', len(sm), 'unique', sm.record.nunique(), 'turns min/median/max', sm.turns.min(), sm.turns.median(), sm.turns.max()); print(sm.model.str.extract(r'^(gpt-3.5|gpt-4o|gpt-4.1|gpt-4|o1)')[0].value_counts().to_dict())
sec('WildChat: recomputed from the per-conversation file'); r = rd('wildchat_records.csv')
for (enc, s), x in r.groupby(['encoding', 'start']):
    w, G = table(x); e = x.pivot(index='record', columns='side', values='eps'); T = x.drop_duplicates('record').set_index('record').turns; b = w.index[w.model & w.user]; k = int((G[b] < 0).sum()); print(enc, s, 'eligible', len(w), 'model', int(w.model.sum()), 'human', int(w.user.sum()), 'both', len(b), 'negative', k, 'median %.3f' % G[b].median(), 'p %.2g' % stats.binomtest(k, len(b)).pvalue)
    if s == 0:
        rng = np.random.default_rng(1); print('   95%% interval of the median %.3f to %.3f' % tuple(np.percentile(np.median(rng.choice(G[b], (10000, len(b))), axis=1), [2.5, 97.5])))
        for lo, hi in ((25, 35), (35, 60), (60, 150), (150, 999)): i = [q for q in b if lo <= T[q] < hi]; print('  ', lo, hi-1, 'eligible', int(((T >= lo) & (T < hi)).sum()), 'both', len(i), 'negative', int((G[i] < 0).sum()), 'median %.3f' % G[i].median())
        print('   only human clears', int((w.user & ~w.model).sum()), 'only model clears', int((w.model & ~w.user).sum()), '| all conversations with both values, share negative %.3f' % (G.dropna() < 0).mean(), 'n', G.notna().sum())
sec('Exploratory: all conversations with a value on both sides, whether or not they clear (starting point 0)')
def allrec(name, d):
    G = d.pivot(index='record', columns='side', values='eps'); G = (G.model-G.user).replace([np.inf, -np.inf], np.nan).dropna(); k = int((G < 0).sum()); print(name, 'n', len(G), 'negative', k, '%.1f%%' % (100*k/len(G)), 'median %.4f' % G.median(), 'p %.2g' % stats.binomtest(k, len(G)).pvalue)
for n in ('minilm256', 'minilm_full', 'nomic'): d = rd(f'starts_{n}.csv'); allrec('C1 '+n, d[d.start == 0])
d = rd('starts_c3.csv'); allrec('C3', d[d.start == 0])
for enc in ('full', 't256'): allrec('WildChat '+enc, r[(r.encoding == enc) & (r.start == 0)])
