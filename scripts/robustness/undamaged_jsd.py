"""JSD beside Omega on the undamaged logs, window grid of Figure 3.
usage: python undamaged_jsd.py CORPUS prepared.json OUT_DIR"""
import csv, json, sys
from collections import Counter, defaultdict
import math
from faults import band, dist, jsd, H
def series(qs, W):
    """rolling mixtures, q_Z over t-W+1..t and q_S over t-W..t-1"""
    acc = defaultdict(float)
    for q in qs[:W]:
        for k, v in q.items(): acc[k] += v/W
    S = dict(acc); hS = H(S)
    for t in range(W, len(qs)):
        for k, v in qs[t-W].items():
            acc[k] -= v/W
            if acc[k] < 1e-14: del acc[k]
        for k, v in qs[t].items(): acc[k] += v/W
        hZ = H(acc)
        ch = qs[t-W].keys() | qs[t].keys(); js = 0.0        # only changed tokens contribute
        for k in ch:
            a, b = acc.get(k, 0.0), S.get(k, 0.0); m = (a+b)/2
            if a > 0: js += a/2*math.log2(a/m)
            if b > 0: js += b/2*math.log2(b/m)
        yield hZ-hS, max(js, 0.0)
        for k in ch:
            if k in acc: S[k] = acc[k]
            else: S.pop(k, None)
        hS = hZ
corpus, src, out = sys.argv[1:4]; rows = []
for rec in json.load(open(src))['data']:
    q = [dist(x) for x in rec['ids'] if x]
    for W in (2, 5, 10, 20, 50):
        s = list(series(q, W))
        if len(s) < 10: continue
        rows.append(dict(corpus=corpus, record=rec['record'], stream=rec['stream'], W=W, readings=len(s), max_abs_omega=round(max(abs(a) for a, _ in s), 5), omega_ratio=round(max(abs(a) for a, _ in s)/band(W), 5),
             omega_signals=sum(abs(a) > band(W)+1e-9 for a, _ in s), max_jsd=round(max(b for _, b in s), 5), jsd_ratio=round(max(b for _, b in s)*W, 5), jsd_signals=sum(b > 1/W+1e-9 for _, b in s), mean_jsd=round(sum(b for _, b in s)/len(s), 6)))
with open(f'{out}/undamaged_{corpus.lower()}.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
for W in (2, 5, 10, 20, 50):
    r = [x for x in rows if x['W'] == W]
    if r: print(corpus, W, 'streams', len(r), 'max ratio Omega %.3f JSD %.3f' % (max(x['omega_ratio'] for x in r), max(x['jsd_ratio'] for x in r)), 'signals', sum(x['omega_signals'] for x in r), sum(x['jsd_signals'] for x in r))
