"""C3 stability over 5 k-means starting points. MiniLM, 256 tokens, k = 2, as published.
usage: python starts_c3.py embed MODEL_DIR pairs.json OUT   |   python starts_c3.py run START - OUT"""
import json, os, sys, time
import numpy as np, pandas as pd, encoders as t2
from sklearn.cluster import KMeans
T0 = time.time(); LIM = float(os.environ.get('LIMIT', 1e9)); cmd, a, src, out = sys.argv[1:5]; os.makedirs(out, exist_ok=True)
if cmd == 'embed':
    import torch
    from transformers import AutoTokenizer, AutoModel
    P = json.load(open(src)); T = P['texts']; tok = AutoTokenizer.from_pretrained(a); mod = AutoModel.from_pretrained(a).eval(); B = 8192
    for i in range(0, len(T), B):
        f = f'{out}/e{i:07d}.npy'
        if os.path.exists(f) or time.time()-T0 > LIM: continue
        x = T[i:i+B]; o = sorted(range(len(x)), key=lambda j: len(x[j])); E = np.zeros((len(x), 384), np.float32)
        for j in range(0, len(x), 128):
            ix = o[j:j+128]; b = tok([x[q] for q in ix], padding=True, truncation=True, max_length=256, return_tensors='pt')
            with torch.no_grad(): h = mod(**b).last_hidden_state
            m = b['attention_mask'].unsqueeze(-1).float(); E[ix] = torch.nn.functional.normalize((h*m).sum(1)/m.sum(1), dim=1).numpy()
        np.save(f+'.tmp.npy', E); os.replace(f+'.tmp.npy', f)
    n = len([f for f in os.listdir(out) if f.startswith('e') and f.endswith('.npy')]); print('blocks', n, 'of', -(-len(T)//B), f'{time.time()-T0:.0f}s')
else:
    s = int(a); G = json.load(open(src)); E = np.vstack([np.load(f'{out}/{f}') for f in sorted(os.listdir(out)) if f.startswith('e') and f.endswith('.npy')])
    f = f'{out}/start{s}.csv'; done = set(pd.read_csv(f).record) if os.path.exists(f) else set(); left = 0; buf = []
    def flush():
        global buf
        if buf: pd.DataFrame(buf).to_csv(f, mode='a', header=not os.path.exists(f), index=False); buf = []
    for g, i, n in G['games']:
        if g in done: continue
        if time.time()-T0 > LIM: left += 1; continue
        EA, EB = E[i:i+n], E[i+n:i+2*n]; ca, cb = (KMeans(2, random_state=s, n_init=10).fit_predict(X).astype(np.int64) for X in (EA, EB))
        for side in ('model', 'user'):
            S, A, Sp = (ca[:-1], cb[:-1], ca[1:]) if side == 'model' else (cb[:-1], ca[1:], cb[1:]); eps, room = t2.eps_from(S, A, Sp, 2); clear = False
            cells = (np.bincount((S*2+A)*2+Sp, minlength=8) > 0).sum()
            if all(len(np.unique(x)) == 2 for x in (S, A, Sp)) and len(S)/cells >= 3 and room > .05:
                rng = np.random.default_rng(t2.seed_of(g, side, 'strat')); _, mk = t2.null_strat(A, S, rng)
                if mk.mean() >= .7:
                    q = [t2.eps_from(S[mk], t2.null_strat(A[mk], S[mk], rng)[0], Sp[mk], 2)[0] for _ in range(2000)]; clear = bool(t2.eps_from(S[mk], A[mk], Sp[mk], 2)[0] > np.quantile(np.array(q)[np.isfinite(q)], .95))
            buf.append(dict(start=s, record=g, side=side, n=n, eps=eps, clear=clear, saturated=bool(eps >= .99)))
        if len(buf) >= 100: flush()
    flush(); print('start', s, 'left', left)
