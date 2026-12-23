"""Vectorised version for long records (same definitions as faults.py).
usage: python faults_fast.py CORPUS prepared.json OUT_DIR W [W ...]
Writes one file per stream in OUT_DIR/parts, so an interrupted run continues where it stopped."""
import csv, glob, json, math, os, sys, time
import numpy as np
from faults import CONDS, SIZES, band, seed, summarise

def ent(X):
    X = np.where(X > 1e-13, X, 1.0); return -(X*np.log2(X)).sum(1)
def mat(lists, idx, V):
    A = np.zeros((len(lists), V))
    for i, x in enumerate(lists):
        u, c = np.unique([idx[k] for k in x], return_counts=True); A[i, u] = c/len(x)
    return A
class Roll:
    def __init__(s, A): s.C = np.vstack([np.zeros((1, A.shape[1])), np.cumsum(A, 0)])
    def sum(s, a, b): return s.C[b]-s.C[a]            # rows a..b-1

def stream(corpus, rec, ph, Ws):
    keep = [i for i, x in enumerate(rec['ids']) if x]
    ids = [rec['ids'][i] for i in keep]; fst = [rec['first'][i] or rec['ids'][i] for i in keep]
    vocab = sorted({k for x in ids for k in x} | {k for x in fst for k in x} | set(ph)); idx = {k: i for i, k in enumerate(vocab)}; V = len(vocab)
    n = len(ids); Q = mat(ids, idx, V); rq = Roll(Q); rf = Roll(mat(fst, idx, V))
    trunc = {s: Roll(mat([x[:max(1, len(x)-math.ceil(s*len(x)))] for x in ids], idx, V)) for s in SIZES}
    phv = mat([ph], idx, V)[0]
    fc = np.zeros((n, V))                                  # first-sentence counts, for summaries
    for i, x in enumerate(fst):
        u, c = np.unique([idx[k] for k in x], return_counts=True); fc[i, u] = c
    rc = Roll(fc); same = np.array([a == b for a, b in zip(fst, ids)])
    rows = []
    for W in Ws:
        if n-W < 10: continue
        T_all = np.arange(W, n); b = band(W); step = max(1, int(4e6//V))
        for q0 in range(0, len(T_all), step):
            T = T_all[q0:q0+step]; Z = rq.sum(T-W+1, T+1)/W; hZ = ent(Z)
            for c, s in CONDS:
                k = max(1, math.ceil(s*W-1e-9)) if s < 1 else 0
                z, hz, ok = Z, hZ, np.ones(len(T), bool); mm = np.ones(len(T))
                if c == 'undamaged': S = rq.sum(T-W, T)/W; mm *= 0
                elif c == 'message_truncation': S = trunc[s].sum(T-W, T)/W
                elif c == 'context_truncation': S = rq.sum(T-W+k, T)/(W-k); mm *= k/W
                elif c == 'context_compaction':
                    m = rc.sum(T-W, T-W+k); S = (rq.sum(T-W+k, T)+m/m.sum(1, keepdims=True))/(W-k+1); mm *= k/W
                elif c == 'misrouting':
                    S = rq.sum(T-W, T); mm *= 1/W
                    for a, t in enumerate(T):
                        no = n-W-1
                        if no <= 0: ok[a] = False; continue
                        r = seed(rec['record'], rec['stream'], W, t); j = r % W; o = (r//W) % no
                        o = o if o < t-W else o+W+1
                        S[a] += Q[o]-Q[t-W+j]
                    S = S/W
                elif c == 'placeholder': S = np.tile(phv, (len(T), 1))
                elif c == 'undeclared_condensing':
                    S = rf.sum(T-W, T)/W; mm = np.array([1-same[t-W:t].mean() for t in T])
                else: z = rf.sum(T-W+1, T+1)/W; hz = ent(z); S = rf.sum(T-W, T)/W; mm *= 0
                hs = ent(S); om = hz-hs; js = np.maximum(ent((z+S)/2)-(hz+hs)/2, 0)
                for a, t in enumerate(T):
                    if ok[a]: rows.append(dict(corpus=corpus, record=rec['record'], stream=rec['stream'], W=W, t=int(t), fault=c, size=s,
                        m_T=round(float(mm[a]), 4), omega=round(float(om[a]), 6), omega_bound=round(b, 6), omega_signal=int(abs(om[a]) > b+1e-9),
                        jsd=round(float(js[a]), 6), jsd_bound=round(1/W, 6), jsd_signal=int(js[a] > 1/W+1e-9)))
    return rows

if __name__ == '__main__':
    corpus, src, out, Ws = sys.argv[1], sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4:]]
    limit = float(os.environ.get('LIMIT', 1e9)); t0 = time.time(); os.makedirs(out+'/parts', exist_ok=True)
    P = json.load(open(src)); D = sorted(P['data'], key=lambda r: len(r['ids'])); left = 0
    for rec in D:
        f = f"{out}/parts/{rec['record']}_{rec['stream']}.json"
        if os.path.exists(f): continue
        if time.time()-t0 > limit: left += 1; continue
        json.dump(stream(corpus, rec, P['placeholder'], Ws), open(f+'.tmp', 'w')); os.replace(f+'.tmp', f)
    print('streams left:', left, f'{time.time()-t0:.0f}s')
    if not left:
        rows = [r for f in sorted(glob.glob(out+'/parts/*.json')) for r in json.load(open(f))]; S = list(summarise(rows))
        for name, R in (('windows', rows), ('summary', S)):
            with open(f'{out}/faults_{corpus.lower()}_{name}.csv', 'w', newline='') as f:
                w = csv.DictWriter(f, R[0].keys()); w.writeheader(); w.writerows(R)
        print('check conditions, signals (must be 0):', sum(r['omega_signal'] or r['jsd_signal'] for r in rows if r['fault'] in ('undamaged', 'declared_condensing')))
