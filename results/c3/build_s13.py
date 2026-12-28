"""Table S13: C3 comparison with the class-specific validation TP counts retained by D as lower bounds.
Input: dvf_runs.csv, written by scripts/verify_v2/dv_final_261030.py (variant 'exact'). dvf_contrasts.csv, from the same script, lists 90% intervals; this table uses nominal two-sided 95% t intervals.
Output: table_S13.csv. Run from the repository root."""
import csv, math, os, statistics as st
D = os.path.dirname(os.path.abspath(__file__)); T9 = 2.262157
R = {(r['state'], r['cond'], r['det'], r['seed']): int(r['p365_alarm']) for r in csv.DictReader(open(f'{D}/dvf_runs.csv')) if r['variant'] in ('ref', 'exact')}
N = dict(Vin='V-in', Vext='V-ext', CVin='C+V-in', CVext='C+V-ext'); p = lambda z: round(100 * (math.exp(z) - 1), 1)
with open(f'{D}/table_S13.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['training_condition', 'method', 'n', 'relative_IAR_change_pct', 'ci95_lo', 'ci95_hi'])
    for s, sn in (('base', 'Base'), ('hn3600', 'HN3600')):
        for c in N:
            v = [math.log(R[s, c, d, k] / R[s, 'D', d, k]) for d in ('waam', 'v8n') for k in '34567']; m = st.mean(v); h = T9 * st.stdev(v) / math.sqrt(len(v)); r = [sn, N[c], len(v), p(m), p(m - h), p(m + h)]; w.writerow(r); print(*r)
