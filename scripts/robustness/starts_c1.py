"""Stability over k-means starting points.
usage: python starts_c1.py NAME N_STARTS TURNS_CSV OUT_DIR
Full procedure (clustering, screens, 2,000 permutations) for starts 0..N-1 at declared k.
Start 0 equals the published procedure. Interrupted runs continue."""
import os, sys, time
import numpy as np, pandas as pd, encoders as t2
import sklearn.cluster as sc
name, N, turns, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
g = pd.read_csv(turns, usecols=['conv_id']).groupby('conv_id').size(); convs = sorted(g[g >= t2.FLOOR].index)
KM = sc.KMeans; start = [0]
class K0(KM):
    def __init__(self, n_clusters=8, *, random_state=0, n_init=10): super().__init__(n_clusters=n_clusters, random_state=start[0], n_init=n_init)
sc.KMeans = K0; f = f'{out}/starts_{name}.csv'; done = set()
if os.path.exists(f): d = pd.read_csv(f); done = set(zip(d.start, d.record))
E = {}; left = 0
for s in range(N):
    start[0] = s
    for c in convs:
        if (s, c) in done: continue
        if time.time()-t2.T0 > t2.LIMIT: left += 1; continue
        if c not in E: z = np.load(f'{out}/cache/{name}/{c}.npz'); E[c] = (z['p'], z['r'])
        r = pd.DataFrame(t2.one(c, *E[c], 'base', False, name)).drop(columns='tag'); r.insert(0, 'start', s); r.to_csv(f, mode='a', header=not os.path.exists(f), index=False)
print(name, 'left', left, f'{time.time()-t2.T0:.0f}s')
