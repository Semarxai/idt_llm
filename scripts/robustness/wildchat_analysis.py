"""Human-model asymmetry across many users.
Reads the fixed sample made by wildchat_select.py on this computer.
Two encodings from one pass of the paper's model (MiniLM):
  full  long messages read completely, in pieces of up to 256 tokens, all token vectors averaged (main)
  t256  first 256 tokens only, as in the paper (second)
Same screens, k rule, 2,000 within-state permutations and seeds as for C1. 10 k-means starts; start 0 is the main result.
Writes wildchat_records.csv (one row per conversation, side, encoding, start; no text)
and wildchat_summary.csv. Interrupted runs continue."""
import glob, json, os, sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import encoders as t2
MODEL = os.environ.get('T3_MODEL', 'sentence-transformers/all-MiniLM-L6-v2')
SAMPLE = os.environ.get('T3_SAMPLE', f'{HERE}/private/sample.jsonl'); OUT = os.environ.get('T3_OUT', f'{HERE}/../../results/robustness'); EMB = os.environ.get('T3_EMB', f'{HERE}/private/emb')
STARTS, BLOCK = 10, 25

def embed_all():
    recs = [json.loads(x) for x in open(SAMPLE)]; os.makedirs(EMB, exist_ok=True)
    todo = [i for i in range(0, len(recs), BLOCK) if not os.path.exists(f'{EMB}/{i:05d}.npz')]
    print(f'{len(recs)} conversations, {len(todo)} blocks to read', flush=True)
    if not todo: return
    import torch
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(MODEL); dev = 'mps' if torch.backends.mps.is_available() else 'cpu'; mod = AutoModel.from_pretrained(MODEL).eval().to(dev)
    cls, sep, pad = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id; t0 = time.time()
    for q, i in enumerate(todo, 1):
        T, span = [], []
        for r in recs[i:i+BLOCK]: span.append((r['record'], len(T), len(r['pairs']))); T += [p[0] for p in r['pairs']]+[p[1] for p in r['pairs']]
        P, n = [], []
        for j, t in enumerate(T):
            ids = tok(t, add_special_tokens=False, truncation=False, verbose=False)['input_ids']; n.append(len(ids))
            for a in range(0, max(1, len(ids)), 254): P.append((j, a, [cls]+ids[a:a+254]+[sep]))
        P.sort(key=lambda x: len(x[2])); acc = np.zeros((len(T), mod.config.hidden_size)); w = np.zeros(len(T)); first = np.zeros_like(acc)
        for b in range(0, len(P), 128):
            B = P[b:b+128]; m = max(len(x[2]) for x in B); X = torch.tensor([x[2]+[pad]*(m-len(x[2])) for x in B], device=dev); A = torch.tensor([[1]*len(x[2])+[0]*(m-len(x[2])) for x in B], device=dev)
            with torch.no_grad(): s = (mod(input_ids=X, attention_mask=A).last_hidden_state*A.unsqueeze(-1).float()).sum(1).float().cpu().numpy()
            for k, (j, a, ids) in enumerate(B):
                acc[j] += s[k]; w[j] += len(ids)
                if a == 0: first[j] = s[k]
        z = lambda v: (v/np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32); F, G = z(acc/w[:, None]), z(first); d = dict(names=np.array([x[0] for x in span]), start=np.array([x[1] for x in span]), n=np.array([x[2] for x in span]), full=F, t256=G, tokens=np.array(n))
        np.savez_compressed(f'{EMB}/{i:05d}.tmp.npz', **d); os.replace(f'{EMB}/{i:05d}.tmp.npz', f'{EMB}/{i:05d}.npz')
        if q % 5 == 0 or q == len(todo): print(f'  read {q}/{len(todo)} blocks, {time.time()-t0:.0f}s', flush=True)

def work(job):
    """one block, one start, both encodings"""
    import warnings; warnings.filterwarnings('ignore')
    import sklearn.cluster as sc
    f, s = job; out = f"{EMB}/res_{os.path.basename(f)[:-4]}_{s:02d}.csv"
    if os.path.exists(out): return 0
    KM = sc.KMeans
    class K0(KM):
        def __init__(self, n_clusters=8, *, random_state=0, n_init=10): super().__init__(n_clusters=n_clusters, random_state=s, n_init=n_init)
    sc.KMeans = K0; rows = []
    try:
        z = np.load(f)
        for enc in ('full', 't256'):
            E = z[enc]
            for g, a, n in zip(z['names'], z['start'], z['n']):
                for r in t2.one(str(g), E[a:a+n], E[a+n:a+2*n], 'base', False, enc): rows.append(dict(encoding=enc, start=s, record=r['record'], side=r['side'], turns=r['n'], k=r['k'], eps=r['eps'], screen_ok=r['screen_ok'], clear=bool(r['clear'] and r['eps'] < 0.99)))
    finally: sc.KMeans = KM
    pd.DataFrame(rows).to_csv(out+'.tmp', index=False); os.replace(out+'.tmp', out); return 1

def summarise(R):
    from scipy import stats
    def row(x, D, **kw):
        d = D[x]; n = len(d); neg = int((d < 0).sum()); rng = np.random.default_rng(20261223)
        ci = np.percentile(np.median(rng.choice(d.to_numpy(), (4000, n)), axis=1), [2.5, 97.5]) if n else [np.nan]*2
        return dict(kw, both_clear=n, negative=neg, share_negative=neg/n if n else np.nan, median=d.median(), ci_low=ci[0], ci_high=ci[1], sign_p=stats.binomtest(neg, n).pvalue if n else np.nan)
    S = []
    for (enc, s), g in R.groupby(['encoding', 'start']):
        w = g.pivot(index='record', columns='side', values='clear').astype(bool); e = g.pivot(index='record', columns='side', values='eps'); T = g.drop_duplicates('record').set_index('record').turns; D = e.model-e.user; b = w.index[w.model & w.user]
        c = dict(encoding=enc, start=s)
        S.append(row(b, D, **c, group='all', eligible=len(w), model_clears=int(w.model.sum()), human_clears=int(w.user.sum()), median_eps_model_acts=e.model[b].median(), median_eps_human_acts=e.user[b].median()))
        for nm, lo, hi in (('25-34 turns', 25, 35), ('35-59 turns', 35, 60), ('60-149 turns', 60, 150), ('150 or more', 150, 10**9)):
            el = T.index[(T >= lo) & (T < hi)]
            if len(el): S.append(row([i for i in b if i in set(el)], D, **c, group=nm, eligible=len(el)))
    S = pd.DataFrame(S); S.round(5).to_csv(f'{OUT}/wildchat_summary.csv', index=False); return S

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); embed_all()
    F = sorted(x for x in glob.glob(f'{EMB}/*.npz') if '.tmp' not in x); jobs = [(f, s) for s in range(STARTS) for f in F]
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
    n = max(1, (os.cpu_count() or 4)-2); t0 = time.time(); print(f'{len(jobs)} steps on {n} cores', flush=True)
    with Pool(n) as p:
        for i, _ in enumerate(p.imap_unordered(work, jobs), 1):
            if i % 50 == 0 or i == len(jobs): print(f'  {i}/{len(jobs)}, {time.time()-t0:.0f}s', flush=True)
    R = pd.concat([pd.read_csv(x) for x in sorted(glob.glob(f'{EMB}/res_*.csv'))]); R.to_csv(f'{OUT}/wildchat_records.csv', index=False)
    z = [np.load(f) for f in F]; h = np.concatenate([np.concatenate([x['tokens'][a:a+n_] for a, n_ in zip(x['start'], x['n'])]) for x in z]); m = np.concatenate([np.concatenate([x['tokens'][a+n_:a+2*n_] for a, n_ in zip(x['start'], x['n'])]) for x in z])
    print(f'messages over the 256-token limit: human {np.mean(h > 254):.1%}, model {np.mean(m > 254):.1%}')
    S = summarise(R); a = S[S.group == 'all']
    print(a[['encoding', 'start', 'eligible', 'both_clear', 'negative', 'median', 'sign_p']].round(4).to_string(index=False)); print('DONE')
