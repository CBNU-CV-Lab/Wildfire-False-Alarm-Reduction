#!/usr/bin/env python3
"""C2 판정 범위·분모 재집계. 입력: p365_realfire_units_r3.csv(5e4e4501), judgments.jsonl(0e3676c9), p365_realfire_A_r3.txt(c1e201d9), far_manual_coverage_v8s67_r3.csv(db48e15c).
사용: python3 -I build_c2_denominator.py <dir with the 4 files>  → c2_denominator_counts.csv"""
import csv, json, sys, os, collections, statistics as st
D = sys.argv[1]
U = list(csv.DictReader(open(f'{D}/p365_realfire_units_r3.csv'))); L = [json.loads(l) for l in open(f'{D}/judgments.jsonl')]
A = [l.strip() for l in open(f'{D}/p365_realfire_A_r3.txt') if l.strip()]; C = list(csv.DictReader(open(f'{D}/far_manual_coverage_v8s67_r3.csv')))
imgs = lambda rows: {r['image_file'] for r in rows}
ex = [r for r in U if r['category'] != 'volcano']; F = [r for r in U if r['label'] in ('Fire', 'Smoke')]; Fex = [r for r in F if r['category'] != 'volcano']
rows = [('units', len(U)), ('jsonl_lines', len(L)), ('jsonl_uids', len({r['uid'] for r in L}))]
rows += [(f'label_{k}', v) for k, v in sorted(collections.Counter(r['label'] for r in U).items())]
rows += [(f'judgment_{k}', v) for k, v in sorted(collections.Counter(r['judgment'] for r in U).items())]
rows += [('final_corrections', sum(1 for r in U if r['final'])), ('volcano_units', sum(1 for r in U if r['category'] == 'volcano')),
         ('judged_images', len(imgs(U))), ('judged_images_exVolc', len(imgs(ex))), ('F_units', len(F)), ('F_units_exVolc', len(Fex)), ('F_images_exVolc', len(imgs(Fex))),
         ('A_r3_lines', len(A)), ('A_r3_equals_F_images_exVolc', set(A) == imgs(Fex)), ('denominator_exVolc', 36400), ('denominator_exVolc_mA_r3', 36400 - len(A)),
         ('coverage_runs', len(C)), ('cover_pct_mean', round(st.mean(float(r['cover_pct']) for r in C), 1)), ('cover_pct_min', min(float(r['cover_pct']) for r in C)), ('cover_pct_max', max(float(r['cover_pct']) for r in C)),
         ('alarm_mean', round(st.mean(float(r['alarm']) for r in C), 1)), ('in_F_mean', round(st.mean(float(r['in_F']) for r in C), 1)), ('F_pct_mean', round(st.mean(float(r['F_pct']) for r in C), 2))]
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'c2_denominator_counts.csv'), 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['item', 'value']); w.writerows(rows)
for k, v in rows: print(f'{k:32s} {v}')
