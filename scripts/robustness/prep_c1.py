"""Tokenizes C1 (Llama-2 tokenizer).   usage: python prep_c1.py TURNS_CSV WORK_DIR
C1 text and tokens are not released, so this step needs the private source file."""
import csv, json, os, re, subprocess, sys
csv.field_size_limit(10**9)
src, work = sys.argv[1], os.path.abspath(sys.argv[2])
f = lambda s: re.split(r'(?<=[.!?])\s|\n', s.strip(), maxsplit=1)[0]
C = {}
for x in csv.DictReader(open(src, encoding='utf-8')): C.setdefault(x['conv_id'], []).append(x)
rows, T = [], []
for k in sorted(C):
    if len(C[k]) < 25: continue
    g = sorted(C[k], key=lambda x: float(x['Turn']))
    for s, c in (('prompt', 'Prompt'), ('response', 'Response')):
        for x in g: rows.append((k, s)); T.append(x[c] or '')
json.dump(T, open(work+'/t.json', 'w')); json.dump([f(x) for x in T]+['Error: content unavailable.'], open(work+'/f.json', 'w'))
for a, b in (('t', 'ti'), ('f', 'fi')): subprocess.run(['node', 'tokenize.mjs', f'{work}/{a}.json', f'{work}/{b}.json'], cwd=os.path.dirname(os.path.abspath(__file__)), check=True)
I, F, D = json.load(open(work+'/ti.json')), json.load(open(work+'/fi.json')), {}
for r, a, b in zip(rows, I, F):
    d = D.setdefault(r, dict(record=r[0], stream=r[1], ids=[], first=[])); d['ids'].append(a); d['first'].append(b)
json.dump(dict(placeholder=F[-1], data=list(D.values())), open(work+'/c1.json', 'w')); print(len(D)//2, 'conversations', len(I), 'messages')
