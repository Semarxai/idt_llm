"""Tokenizes the eight C2 runs (Llama-2 tokenizer).   usage: python prep_c2.py WORK_DIR
Writes WORK_DIR/c2.json for faults.py and undamaged_jsd.py. Needs node; run "npm install" in this folder once."""
import csv, json, os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); work = os.path.abspath(sys.argv[1]); os.makedirs(work, exist_ok=True)
first = lambda s: re.split(r'(?<=[.!?])\s|\n', s.strip(), maxsplit=1)[0]
R = {}
for x in csv.DictReader(open(f'{HERE}/../../data/c2/omega_advancement_test_v1_turns.csv', encoding='utf-8')): R.setdefault(x['run_id'], []).append(x)
rows, T = [], []
for k in sorted(R):
    g = sorted(R[k], key=lambda x: int(x['turn']))
    for s in ('prompt', 'response'):
        for x in g: rows.append((k.split('_')[1], s)); T.append(x[s])
json.dump(T, open(f'{work}/t.json', 'w')); json.dump([first(x) for x in T]+['Error: content unavailable.'], open(f'{work}/f.json', 'w'))
for a, b in (('t', 'ti'), ('f', 'fi')): subprocess.run(['node', 'tokenize.mjs', f'{work}/{a}.json', f'{work}/{b}.json'], cwd=HERE, check=True)
F, D = json.load(open(f'{work}/fi.json')), {}
for r, a, b in zip(rows, json.load(open(f'{work}/ti.json')), F):
    d = D.setdefault(r, dict(record=r[0], stream=r[1], ids=[], first=[])); d['ids'].append(a); d['first'].append(b)
json.dump(dict(placeholder=F[-1], data=list(D.values())), open(f'{work}/c2.json', 'w')); print(len(D)//2, 'runs', len(T), 'messages')
