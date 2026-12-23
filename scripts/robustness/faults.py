"""Injected faults between two taps.

usage: python faults.py CORPUS prepared.json OUT_DIR W [W ...]
prepared.json: list of {record, stream, ids:[token ids per message], first:[token ids of
first sentence per message]}, plus the placeholder ids. No message text is needed.

Sent window     : messages t-W+1 .. t   (tap 1)
Received window : messages t-W .. t-1   (tap 2), W slots, damaged as declared.
Messages that arrive are weighted equally. Thresholds use the declared W:
  Omega: |Omega| > h2(1/W) + (1/W) log2(m-1), m = 32,000     JSD: JSD > 1/W (bits)
"""
import csv, hashlib, json, math, os, sys
from collections import Counter, defaultdict

M = 32000
def h2(x): return -x*math.log2(x)-(1-x)*math.log2(1-x)
def band(W): return h2(1/W) + math.log2(M-1)/W
def H(p): return -sum(v*math.log2(v) for v in p.values() if v > 0)
def dist(ids):
    n = len(ids); return {k: v/n for k, v in Counter(ids).items()}
def mix(ds):
    out = defaultdict(float); w = 1/len(ds)
    for d in ds:
        for k, v in d.items(): out[k] += w*v
    return out
def jsd(p, q):
    s = 0.0
    for k in p.keys() | q.keys():
        a, b = p.get(k, 0.0), q.get(k, 0.0); m = (a+b)/2
        if a > 0: s += a/2*math.log2(a/m)
        if b > 0: s += b/2*math.log2(b/m)
    return max(s, 0.0)
def seed(*a): return int(hashlib.md5('|'.join(map(str, a)).encode()).hexdigest()[:8], 16)

SIZES = (.10, .20, .40, .60)
CONDS = [('undamaged', 0)] + [('message_truncation', s) for s in SIZES] + \
        [('context_truncation', s) for s in SIZES] + \
        [('context_compaction', s) for s in SIZES[1:]] + \
        [('misrouting', 1), ('placeholder', 1), ('undeclared_condensing', 1), ('declared_condensing', 1)]

def run(corpus, data, placeholder, Ws):
    ph = dist(placeholder)
    for rec in data:
        # empty messages are dropped, as in the released closure code
        keep = [i for i, x in enumerate(rec['ids']) if x]
        ids = [rec['ids'][i] for i in keep]
        fst = [rec['first'][i] or rec['ids'][i] for i in keep]
        q, qf = [dist(x) for x in ids], [dist(x) for x in fst]
        qt = {s: [dist(x[:max(1, len(x)-math.ceil(s*len(x)))]) for x in ids] for s in SIZES}
        n = len(q)
        for W in Ws:
            if n - W < 10: continue                       # minimum-readings rule
            b = band(W)
            for t in range(W, n):
                sent, slots = range(t-W+1, t+1), list(range(t-W, t))
                Z, Zf = mix([q[i] for i in sent]), None
                for c, s in CONDS:
                    k = max(1, math.ceil(s*W - 1e-9)) if s < 1 else 0
                    z = Z; mism = 1.0
                    if c == 'undamaged': d = [q[i] for i in slots]; mism = 0.0
                    elif c == 'message_truncation':
                        d = [qt[s][i] for i in slots]
                    elif c == 'context_truncation': d = [q[i] for i in slots[k:]]; mism = k/W
                    elif c == 'context_compaction':
                        d = [dist([x for i in slots[:k] for x in fst[i]])] + [q[i] for i in slots[k:]]; mism = k/W
                    elif c == 'misrouting':
                        out = [i for i in range(n) if i < t-W or i > t]
                        if not out: continue
                        r = seed(rec['record'], rec['stream'], W, t)
                        j = r % W; d = [q[i] for i in slots]; d[j] = q[out[(r//W) % len(out)]]; mism = 1/W
                    elif c == 'placeholder': d = [ph]*W
                    elif c == 'undeclared_condensing':
                        d = [qf[i] for i in slots]; mism = sum(fst[i] != ids[i] for i in slots)/W
                    else:
                        z = mix([qf[i] for i in sent]); d = [qf[i] for i in slots]; mism = 0.0
                    r_ = mix(d); om, js = H(z)-H(r_), jsd(z, r_)
                    yield dict(corpus=corpus, record=rec['record'], stream=rec['stream'], W=W, t=t, fault=c, size=s,
                               m_T=round(mism, 4), omega=round(om, 6), omega_bound=round(b, 6), omega_signal=int(abs(om) > b+1e-9),
                               jsd=round(js, 6), jsd_bound=round(1/W, 6), jsd_signal=int(js > 1/W+1e-9))

def summarise(rows):
    g = defaultdict(list)
    for r in rows: g[r['W'], r['fault'], r['size']].append(r)
    base = {W: [sum(abs(r['omega']) for r in v)/len(v), sum(r['jsd'] for r in v)/len(v)]
            for (W, f, s), v in g.items() if f == 'undamaged'}
    order = {c: i for i, c in enumerate(CONDS)}
    for (W, f, s), v in sorted(g.items(), key=lambda x: (x[0][0], order[x[0][1:]])):
        n = len(v); streams = {(r['record'], r['stream']) for r in v}
        so = {(r['record'], r['stream']) for r in v if r['omega_signal']}; sj = {(r['record'], r['stream']) for r in v if r['jsd_signal']}
        ao, aj = sum(abs(r['omega']) for r in v)/n, sum(r['jsd'] for r in v)/n
        yield dict(corpus=v[0]['corpus'], W=W, fault=f, size=s, windows=n, streams=len(streams), mean_m_T=round(sum(r['m_T'] for r in v)/n, 3),
                   mean_abs_omega=round(ao, 4), omega_over_bound=round(ao/band(W), 3), omega_x_undamaged=round(ao/base[W][0], 2),
                   omega_windows_signal=round(sum(r['omega_signal'] for r in v)/n, 6), omega_streams_signal=len(so),
                   mean_jsd=round(aj, 4), jsd_over_bound=round(aj*W, 3), jsd_x_undamaged=round(aj/base[W][1], 2),
                   jsd_windows_signal=round(sum(r['jsd_signal'] for r in v)/n, 6), jsd_streams_signal=len(sj))

if __name__ == '__main__':
    corpus, src, out, Ws = sys.argv[1], sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4:]]
    os.makedirs(out, exist_ok=True); P = json.load(open(src))
    rows = list(run(corpus, P['data'], P['placeholder'], Ws))
    S = list(summarise(rows))
    for name, R in (('windows', rows), ('summary', S)):
        with open(f'{out}/faults_{corpus.lower()}_{name}.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, R[0].keys()); w.writeheader(); w.writerows(R)
    bad = sum(r['omega_signal'] or r['jsd_signal'] for r in rows if r['fault'] in ('undamaged', 'declared_condensing'))
    print('check conditions, signals (must be 0):', bad)
    for r in S: print(*[r[k] for k in ('W','fault','size','windows','mean_m_T','omega_over_bound','omega_windows_signal','jsd_over_bound','jsd_x_undamaged','jsd_windows_signal')], sep='\t')
