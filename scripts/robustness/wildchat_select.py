"""Count eligible conversations in WildChat-4.8M.
The same rules apply to WildChat-1M (set WILDCHAT_RELEASE and WILDCHAT_REVISION). Each downloaded file is
read, then deleted from the temporary folder, so little disk space is needed.
No contribution value is computed here.
Downloads the public files one at a time, keeps only eligible conversations,
and deletes nothing that belongs to other programs. Interrupted runs continue.
Writes, next to this file:
  wildchat_selection.csv     how many conversations are left after each rule
  wildchat_sample.csv    identifiers of the fixed sample (no text)
  private/sample.jsonl        the sample itself; stays on this computer"""
import csv, glob, hashlib, json, os, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); RES, PRI, TMP = f'{HERE}/../../results/robustness', f'{HERE}/private', os.path.expanduser('~/wildchat_tmp')
FLOOR, CAP, MIN_DISTINCT, SEED = 25, 2000, 10, 20261223

def norm(t): return ' '.join((t or '').split())
def pairs(conv):
    """user -> assistant pairs, in order; None if the roles do not alternate"""
    r = [m.get('role') for m in conv]
    if len(r) % 2 or any(x != ('user', 'assistant')[i % 2] for i, x in enumerate(r)): return None
    return [(conv[i].get('content') or '', conv[i+1].get('content') or '') for i in range(0, len(conv), 2)]

def scan(files_iter, part_dir):
    import pyarrow.parquet as pq
    for name, get in files_iter:
        out = f'{part_dir}/{name}.json'
        if os.path.exists(out): continue
        t0 = time.time(); path = get(); c = dict(rows=0, english=0, turns=0, alternating=0, nonempty=0); keep = []
        f = pq.ParquetFile(path)
        cols = [x for x in ('conversation_hash', 'conversation', 'turn', 'language', 'model', 'hashed_ip') if x in f.schema_arrow.names]
        for b in f.iter_batches(batch_size=512, columns=cols):
            for x in b.to_pylist():
                c['rows'] += 1
                if x['language'] != 'English': continue
                c['english'] += 1
                if (x['turn'] or 0) < FLOOR: continue
                c['turns'] += 1; p = pairs(x['conversation'])
                if not p: continue
                c['alternating'] += 1
                if any(not norm(a) or not norm(b_) for a, b_ in p): continue
                c['nonempty'] += 1
                ip = x.get('hashed_ip') or next((m.get('hashed_ip') for m in x['conversation'] if m.get('hashed_ip')), None)
                keep.append(dict(id=x['conversation_hash'], model=x['model'], ip=ip, pairs=p))
        f.close()
        json.dump(dict(count=c, keep=keep), open(out+'.tmp', 'w')); os.replace(out+'.tmp', out)
        if os.path.abspath(path).startswith(os.path.abspath(TMP)+os.sep): os.remove(path)     # only our own temporary download
        print(f'{name}: {c["rows"]} conversations, {len(keep)} long enough, {time.time()-t0:.0f}s', flush=True)

def select(part_dir):
    tot, K = {}, []
    for f in sorted(glob.glob(f'{part_dir}/*.json')):
        d = json.load(open(f)); K += d['keep']
        for k, v in d['count'].items(): tot[k] = tot.get(k, 0)+v
    steps = [('all conversations in the public release', tot['rows']), ('English', tot['english']), (f'{FLOOR} turns or more', tot['turns']), ('user and assistant alternate', tot['alternating']), ('no empty message', tot['nonempty'])]
    # duplicates and beginnings of longer conversations: compare running hashes of the message sequence
    def run(p):
        h = hashlib.md5(); out = []
        for a, b in p: h.update((norm(a)+'\x1f'+norm(b)+'\x1e').encode()); out.append(h.hexdigest())
        return out
    K.sort(key=lambda x: (-len(x['pairs']), x['id'])); seen, U = set(), []
    for x in K:
        r = run(x['pairs'])
        if r[-1] in seen: continue
        seen.update(r[FLOOR-1:]); U.append(x)
    steps.append(('duplicates and beginnings of longer ones removed', len(U)))
    U = [x for x in U if len({norm(a) for a, _ in x['pairs']}) >= MIN_DISTINCT]; steps.append((f'at least {MIN_DISTINCT} different human messages', len(U)))
    noip = sum(not x['ip'] for x in U); U = [x for x in U if x['ip']]; steps.append(('user address (hashed) available', len(U)))
    by = {}
    for x in sorted(U, key=lambda x: x['id']): by.setdefault(x['ip'], []).append(x)
    rng = random.Random(SEED); S = [rng.choice(by[k]) for k in sorted(by)]; steps.append(('one random conversation per user address', len(S)))
    if len(S) > CAP: S = rng.sample(S, CAP)
    steps.append((f'sample (at most {CAP})', len(S))); return steps, S

def finish(steps, S):
    os.makedirs(RES, exist_ok=True)
    n = [len(x['pairs']) for x in S]; steps += [(f'  sample, {a} turns', sum(lo <= v < hi for v in n)) for a, lo, hi in (('25-149', 25, 150), ('150-399', 150, 400), ('400 or more', 400, 10**9))]
    with open(f'{RES}/wildchat_selection.csv', 'w', newline='') as f: w = csv.writer(f); w.writerow(['rule', 'conversations']); w.writerows(steps)
    with open(f'{RES}/wildchat_sample.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['record', 'conversation_hash', 'model', 'turns'])
        w.writerows((f'wc_{i:04d}', x['id'], x['model'], len(x['pairs'])) for i, x in enumerate(S))
    with open(f'{PRI}/sample.jsonl', 'w') as f:
        for i, x in enumerate(S): f.write(json.dumps(dict(record=f'wc_{i:04d}', pairs=x['pairs']))+'\n')
    for a, b in steps: print(f'{b:>9,}  {a}')

if __name__ == '__main__':
    P = f'{PRI}/parts'; os.makedirs(P, exist_ok=True)
    if len(sys.argv) > 1: it = [(os.path.basename(p), lambda p=p: p) for p in sys.argv[1:]]
    else:
        from huggingface_hub import HfApi, hf_hub_download
        R = os.environ.get('WILDCHAT_RELEASE', 'allenai/WildChat-4.8M')
        rev = os.environ.get('WILDCHAT_REVISION', 'c827c6df8fcf008219ffaffa4d1dd77491099367'); os.makedirs(RES, exist_ok=True); open(f'{RES}/dataset_revision.txt', 'a').write(f'{R} {rev} {time.strftime("%Y-%m-%d")}\n')
        names = sorted(x for x in HfApi().list_repo_files(R, repo_type='dataset', revision=rev) if x.endswith('.parquet'))
        print(len(names), 'files to read', flush=True); it = [(os.path.basename(x), lambda x=x: hf_hub_download(R, x, repo_type='dataset', revision=rev, local_dir=TMP)) for x in names]
    scan(it, P); finish(*select(P)); print('DONE')
