"""Prepares the eligible PhotoBook games.   usage: python prep_c3.py PHOTOBOOK_LOGS_DIR WORK_DIR
Writes WORK_DIR/c3.json (tokens, for undamaged_jsd.py) and WORK_DIR/c3_pairs.json (texts, for starts_c3.py)."""
import glob, json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f'{HERE}/../../src')
from photobook_pairs import parse_game
logs, work = sys.argv[1], os.path.abspath(sys.argv[2]); os.makedirs(work, exist_ok=True); R, T, P, G = [], [], [], []
for f in sorted(glob.glob(f'{logs}/**/*.json', recursive=True)):
    if '__MACOSX' in f: continue
    p = parse_game(f)
    if p is None or p[4]: continue
    A, B = p[0], p[1]; n = min(len(A), len(B))
    if n < 25: continue
    g = os.path.basename(f)[:-5]; G.append([g, len(P), n]); P += A[:n]+B[:n]
    for s, X in (('A', A), ('B', B)):
        for x in X[:n]: R.append((g, s)); T.append(x[1:] if x[:1] == ' ' else x)   # one leading space is absorbed, as in the released tokenization
json.dump(dict(texts=P, games=G), open(f'{work}/c3_pairs.json', 'w')); json.dump(T, open(f'{work}/t3.json', 'w'))
subprocess.run(['node', 'tokenize.mjs', f'{work}/t3.json', f'{work}/i3.json'], cwd=HERE, check=True); D = {}
for r, i in zip(R, json.load(open(f'{work}/i3.json'))): D.setdefault(r, dict(record=r[0], stream=r[1], ids=[]))['ids'].append(i)
json.dump(dict(data=list(D.values())), open(f'{work}/c3.json', 'w')); print(len(G), 'games', len(T), 'messages')
