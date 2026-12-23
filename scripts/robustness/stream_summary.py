"""Per-stream counts of windows above the bounds, from the window file of faults.py or faults_fast.py.
usage: python stream_summary.py WINDOWS_CSV OUT_CSV
jsd_signals_arrived: the divergence bound uses the number of messages that arrive instead of the declared W."""
import csv, math, sys
G = {}
for r in csv.DictReader(open(sys.argv[1])):
    W, s = int(r['W']), float(r['size']); k = max(1, math.ceil(s*W-1e-9)) if s < 1 else 0
    m = W-k if r['fault'] == 'context_truncation' else W-k+1 if r['fault'] == 'context_compaction' else W
    g = G.setdefault((r['corpus'], r['record'], r['stream'], W, r['fault'], r['size']), [0]*4)
    for i, v in enumerate((1, int(r['omega_signal']), int(r['jsd_signal']), int(float(r['jsd']) > 1/m+1e-6))): g[i] += v
with open(sys.argv[2], 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['corpus', 'record', 'stream', 'W', 'fault', 'size', 'windows', 'omega_signals', 'jsd_signals', 'jsd_signals_arrived'])
    w.writerows([*k, *v] for k, v in G.items())
