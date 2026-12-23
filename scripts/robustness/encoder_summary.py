"""Summary of the encoder comparison.
usage: python encoder_summary.py OUT_DIR NAME [NAME ...]"""
import glob, os, sys
import numpy as np, pandas as pd
from scipy import stats
out = sys.argv[1]; CONF = ['k-declared_separate', 'k-minus1_separate', 'k-plus1_separate', 'k-declared_shared', 'k-2fixed_separate']
def load(n, c):
    r = pd.read_csv(f'{out}/grid_{n}_{c}.csv'); w = r.pivot(index='record', columns='side', values='clear').astype(bool); e = r.pivot(index='record', columns='side', values='eps')
    return w, e, r.drop_duplicates('record').set_index('record')
def boot(d):
    rng = np.random.default_rng(20261223); m = np.median(rng.choice(d, (10000, len(d))), axis=1); return np.percentile(m, [2.5, 97.5])
w0, e0, _ = load('minilm256', CONF[0]); orig = w0.index[w0.model & w0.user]; rows = []; strata = []
for n in sys.argv[2:]:
    fam = []
    for c in CONF:
        w, e, r = load(n, c); D = e.model-e.user; both = w.index[w.model & w.user]; d = D[both].to_numpy(); lo, hi = boot(d); o = D[orig].dropna()
        fam.append(dict(encoder=n, config=c, model_clears=int(w.model.sum()), human_clears=int(w.user.sum()), both_clear=len(d), negative=int((d < 0).sum()), median=round(np.median(d), 4), ci_low=round(lo, 4), ci_high=round(hi, 4),
            sign_p=stats.binomtest(int((d < 0).sum()), len(d)).pvalue, median_eps_model_acts=round(e.model[both].median(), 4), median_eps_human_acts=round(e.user[both].median(), 4),
            original24_n=len(o), original24_negative=int((o < 0).sum()), original24_median=round(o.median(), 4), of_original24_still_clear=int(orig.isin(both).sum())))
        if c == CONF[0]:
            for k, g in r.groupby('k'):
                x = D[[i for i in g.index if i in set(both)]]; strata.append(dict(encoder=n, k=k, eligible=len(g), both_clear=len(x), negative=int((x < 0).sum()), median=round(x.median(), 4)))
    m = 0
    for j, r in enumerate(sorted(fam, key=lambda r: r['sign_p'])): m = max(m, min(1, r['sign_p']*(len(fam)-j))); r['holm_within_encoder'] = m
    rows += fam
new = sorted((r for r in rows if r['encoder'] != 'minilm256'), key=lambda r: r['sign_p']); m = 0
for j, r in enumerate(new): m = max(m, min(1, r['sign_p']*(len(new)-j))); r['holm_over_ten'] = m      # reported value
S = pd.DataFrame(rows); S.to_csv(f'{out}/encoder_summary.csv', index=False); pd.DataFrame(strata).to_csv(f'{out}/encoder_strata.csv', index=False)
print(S.drop(columns=['holm_within_encoder']).to_string(index=False)); print(pd.DataFrame(strata).to_string(index=False))
