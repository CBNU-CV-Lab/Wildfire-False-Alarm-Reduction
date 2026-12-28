"""Table S20: leave-one-seed-out range and seed-block bootstrap of the four headline reductions on Places365-exVolc.
Reduction = 100 * (1 - exp(mean over seeds of the log ratio of alarmed-image counts)). For C3 the log ratios of both detectors sharing a seed are averaged first, so they stay in one block.
Bootstrap: all 5^5 = 3,125 ordered resamples of the five seed blocks; 2.5th and 97.5th percentiles (linear interpolation).
Input: results/c1/C1_02_run_level_metrics_a5k.csv, results/c3/C3_05_results_by_seed_261018s67.csv. Output: table_S20.csv. Run from the repository root."""
import csv, itertools, math, os
D = os.path.dirname(os.path.abspath(__file__)); rd = lambda p: list(csv.DictReader(open(f'{D}/../{p}'))); SEEDS = '34567'; DET = (('waam', 'WAE-YOLO'), ('v8n', 'YOLOv8n'))
red = lambda z: 100 * (1 - math.exp(sum(z) / len(z)))
def pct(v, p): k = (len(v) - 1) * p; i = int(k); return v[i] + (v[min(i + 1, len(v) - 1)] - v[i]) * (k - i)
C1 = {(r['detector'], r['train_arm'], r['seed']): int(r['fa_image_count']) for r in rd('c1/C1_02_run_level_metrics_a5k.csv') if r['eval_set'] == 'Places365 exVolc'}
C3 = {(r['det'], r['state'], r['cond'], r['seed']): int(r['p365_alarm']) for r in rd('c3/C3_05_results_by_seed_261018s67.csv')}
B = {f'{n} G3600/DUP3600': [math.log(C1[d, 'nGc3600', s] / C1[d, 'ndup3600', s]) for s in SEEDS] for d, n in DET}
B.update({f'{n} V-ext/D': [sum(math.log(C3[d, st, 'Vext', s] / C3[d, st, 'D', s]) for d, _ in DET) / 2 for s in SEEDS] for st, n in (('base', 'Base'), ('hn3600', 'HN3600'))})
with open(f'{D}/table_S20.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['contrast', 'reduction_pct', 'loo_min', 'loo_max', 'bootstrap_lo', 'bootstrap_hi', 'n_resamples'])
    for n, b in B.items():
        loo = [red(b[:i] + b[i + 1:]) for i in range(5)]; bs = sorted(red(z) for z in itertools.product(b, repeat=5)); r = [n, *(round(x, 1) for x in (red(b), min(loo), max(loo), pct(bs, .025), pct(bs, .975))), len(bs)]; w.writerow(r); print(*r)
