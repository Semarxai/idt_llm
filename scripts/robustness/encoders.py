"""Effect of the 256-token limit.

usage: python encoders.py embed  minilm_full MODEL_DIR TURNS_CSV OUT_DIR
       python encoders.py embed  nomic       MODEL_DIR TURNS_CSV OUT_DIR
       python encoders.py run    NAME        -         TURNS_CSV OUT_DIR   (cache in OUT_DIR/cache/NAME)
minilm_full : same model as the paper; long messages are cut into pieces of up to 254 content
              tokens (256 with the two special tokens) and all token vectors are averaged.
              A message within the limit gets exactly the embedding used in the paper.
nomic       : nomic-embed-text-v1.5, whole message up to 8,192 tokens, prefix "clustering: ".
Estimator, screens, permutation reference, seeds and k rule are the same as in scripts/run_sensitivity.py. The minilm256 embeddings are the cache of that script.
Interrupted runs continue. LIMIT (seconds) stops a run early on purpose."""
import csv, hashlib, os, sys, time
import numpy as np, pandas as pd
from scipy import stats

NPERM, MINN, COVER, FLOOR = 2000, 5, 0.70, 25
LIMIT = float(os.environ.get('LIMIT', 1e9)); T0 = time.time()

def embed_cmd(name, model, df, convs, out):
    import torch
    from transformers import AutoTokenizer, AutoModel
    import transformers
    v = tuple(int(x) for x in transformers.__version__.split('.')[:2])
    if name == 'nomic' and v < (5, 5): sys.exit('transformers 5.5 or newer is needed for this model')
    # beyond 2,048 tokens the model card asks for these settings; shorter messages are not affected
    kw = dict(rope_parameters={'rope_theta': 1000.0, 'rope_type': 'dynamic', 'factor': 2.0}) if name == 'nomic' else {}
    tok = AutoTokenizer.from_pretrained(model); mod = AutoModel.from_pretrained(model, **kw).eval()
    dev = 'mps' if name == 'nomic' and torch.backends.mps.is_available() else 'cpu'; mod.to(dev); print('model loaded, running on', dev, flush=True)
    maxc = 254 if name == 'minilm_full' else 8190; pre = 'clustering: ' if name == 'nomic' else ''
    cls, sep, pad = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id
    D = f'{out}/cache/{name}'; os.makedirs(D, exist_ok=True)
    def embed(texts):
        P = []                                              # (message, ids)
        n_tok = []
        for i, t in enumerate(texts):
            ids = tok(pre+str(t), add_special_tokens=False, truncation=False, verbose=False)['input_ids']; n_tok.append(len(ids))
            for a in range(0, max(1, len(ids)), maxc): P.append((i, [cls]+ids[a:a+maxc]+[sep]))
        acc = None; w = np.zeros(len(texts)); P.sort(key=lambda x: len(x[1])); j = 0
        while j < len(P):
            L = len(P[j][1]); b = P[j:j+64]
            while len(b) > 1 and len(b)*len(b[-1][1]) > 16384: b = b[:max(1, len(b)//2)]
            if len(b[-1][1]) > 2048: b = b[:max(1, sum(len(x[1]) <= 2048 for x in b))]   # longer ones singly
            m = max(len(x[1]) for x in b)
            X = torch.tensor([x[1]+[pad]*(m-len(x[1])) for x in b], device=dev); A = torch.tensor([[1]*len(x[1])+[0]*(m-len(x[1])) for x in b], device=dev)
            with torch.no_grad(): h = mod(input_ids=X, attention_mask=A, token_type_ids=torch.zeros_like(X)).last_hidden_state
            s = (h*A.unsqueeze(-1).float()).sum(1).float().cpu().numpy()
            if acc is None: acc = np.zeros((len(texts), s.shape[1]))
            for k, (i, ids) in enumerate(b): acc[i] += s[k]; w[i] += len(ids)
            j += len(b)
        v = acc/w[:, None]; return (v/np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32), np.array(n_tok)
    left = 0
    for cid in convs:
        f = f'{D}/{cid}.npz'
        if os.path.exists(f): continue
        if time.time()-T0 > LIMIT: left += 1; continue
        d = df[df.conv_id == cid].sort_values('Turn'); part = {}
        # long conversations are embedded in blocks of 100 turns, saved separately
        done = True
        for a in range(0, len(d), 100):
            g = f'{D}/{cid}.part{a}.npz'
            if not os.path.exists(g):
                if time.time()-T0 > LIMIT: done = False; break
                e = d.iloc[a:a+100]; p, np_ = embed(e['Prompt'].fillna('').tolist()); r, nr = embed(e['Response'].fillna('').tolist())
                np.savez_compressed(g+'.tmp.npz', p=p, r=r, np_=np_, nr=nr); os.replace(g+'.tmp.npz', g)
        if not done: left += 1; continue
        Z = [np.load(f'{D}/{cid}.part{a}.npz') for a in range(0, len(d), 100)]
        np.savez_compressed(f+'.tmp.npz', **{k: np.concatenate([z[k] for z in Z]) for k in ('p', 'r', 'np_', 'nr')}); os.replace(f+'.tmp.npz', f)
        for a in range(0, len(d), 100): 
            try: os.remove(f'{D}/{cid}.part{a}.npz')
            except OSError: pass
        print(f'{cid} n={len(d)} {time.time()-T0:.0f}s', flush=True)
    print('conversations left:', left)

# ------------------------------------------------ copied from run_sensitivity.py
def mm_entropy(counts):
    c = counts[counts > 0]; N = c.sum()
    if N <= 0: return 0.0
    p = c/N; return float(-(p*np.log2(p)).sum()+(len(c)-1)/(2*N*np.log(2)))
def eps_from(S, A, Sp, k):
    hS = mm_entropy(np.bincount(S, minlength=k)); hSS = mm_entropy(np.bincount(S*k+Sp, minlength=k*k))
    hSA = mm_entropy(np.bincount(S*k+A, minlength=k*k)); hSAS = mm_entropy(np.bincount((S*k+A)*k+Sp, minlength=k**3))
    room, resid = hSS-hS, hSAS-hSA; return ((room-resid)/room if room > 0 else np.nan), room
def null_strat(A, S, rng, minn=MINN):
    A2 = A.copy(); mask = np.zeros(len(A), bool)
    for s in np.unique(S):
        idx = np.where(S == s)[0]
        if len(idx) >= minn: A2[idx] = rng.permutation(A[idx]); mask[idx] = True
    return A2, mask
def seed_of(*p): return int(hashlib.md5('|'.join(map(str, p)).encode()).hexdigest()[:8], 16)
def kfor(n): return 2 if n < 150 else (3 if n < 400 else 4)
def one(cid, Ep, Er, kmode, shared, tag):
    from sklearn.cluster import KMeans
    n = len(Ep); base = kfor(n); k = {'base': base, 'minus': max(2, base-1), 'plus': base+1, 'fix2': 2}[kmode]; rows = []
    if shared:
        lab = KMeans(k, random_state=0, n_init=10).fit_predict(np.vstack([Ep, Er])); cp, cr = lab[:n], lab[n:]
    else:
        cp = KMeans(k, random_state=0, n_init=10).fit_predict(Ep); cr = KMeans(k, random_state=0, n_init=10).fit_predict(Er)
    cp, cr = cp.astype(np.int64), cr.astype(np.int64)
    for side in ('model', 'user'):
        S, A, Sp = (cp[:-1], cr[:-1], cp[1:]) if side == 'model' else (cr[:-1], cp[1:], cr[1:])
        eps, room = eps_from(S, A, Sp, k); sym = all(len(np.unique(x)) == k for x in (S, A, Sp))
        cells = int((np.bincount((S*k+A)*k+Sp, minlength=k**3) > 0).sum()); ok = sym and cells and len(S)/cells >= 3 and room > 0.05 and eps == eps; clear = False
        if ok:
            rng = np.random.default_rng(seed_of(cid, side, 'strat')); _, mask = null_strat(A, S, rng)
            if mask.mean() >= COVER:
                Sm, Am, Spm = S[mask], A[mask], Sp[mask]; obs = eps_from(Sm, Am, Spm, k)[0]
                vals = [eps_from(Sm, null_strat(Am, Sm, rng)[0], Spm, k)[0] for _ in range(NPERM)]
                clear = bool(obs > np.nanpercentile(vals, 95)); eps = obs
        rows.append(dict(tag=tag, record=cid, side=side, n=n, k=k, eps=eps, screen_ok=bool(ok), clear=clear))
    return rows
CONF = (('base', False, 'k-declared_separate'), ('minus', False, 'k-minus1_separate'), ('plus', False, 'k-plus1_separate'), ('base', True, 'k-declared_shared'), ('fix2', False, 'k-2fixed_separate'))

def run_cmd(name, convs, out):
    left = 0
    for kmode, shared, c in CONF:
        tag = f'{name}_{c}'; f = f'{out}/grid_{tag}.csv'; done = set(pd.read_csv(f).record) if os.path.exists(f) else set()
        for cid in convs:
            if cid in done: continue
            if time.time()-T0 > LIMIT: left += 1; continue
            z = np.load(f'{out}/cache/{name}/{cid}.npz'); pd.DataFrame(one(cid, z['p'], z['r'], kmode, shared, tag)).to_csv(f, mode='a', header=not os.path.exists(f), index=False)
    print('left:', left, f'{time.time()-T0:.0f}s')

if __name__ == '__main__':
    cmd, name, model, turns, out = sys.argv[1:6]; df = pd.read_csv(turns, usecols=['conv_id', 'Turn', 'Prompt', 'Response'] if cmd == 'embed' else ['conv_id'])
    g = df.groupby('conv_id').size(); convs = sorted(g[g >= FLOOR].index); os.makedirs(out, exist_ok=True)
    embed_cmd(name, model, df, convs, out) if cmd == 'embed' else run_cmd(name, convs, out)
