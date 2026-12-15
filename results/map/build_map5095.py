#!/usr/bin/env python3
"""mAP50·mAP50-95·클래스별 AP50 통합표 (두 세대 분리, 재평가 없음). 2026-10-29.
원출처: 3080 = _dump/dump_40/map_summary_g2.csv (yolo val, best.pt, 10/14 dump) / A5000 = reports/c1_prec_261029/input/map_summary_a5k.csv (서버 runs/detect/map_summary_a5k.csv 사본, 10/29 yolo val).
run·det·arm·seed·eval_set 은 reports/c1_prec_261029/input/map_precision_{3080,A5000}.csv (C1-04) 와 같은 규칙으로 연결하고 정밀도·재현율 열도 붙인다.
mAP50_95 = COCO 방식 IoU 0.50:0.95 평균 (ultralytics metrics.box.map). AP50_smoke / AP50_fire = 클래스별 AP@0.50 (ultralytics ap50 per class index; FASDD remap 뒤에도 idx0=smoke, idx1=fire = 문서 27 §4-2).
사용: python3 -I build_map5095.py"""
import hashlib, pandas as pd, sys, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
R = '../..'
def md5(p):
    return hashlib.md5(open(p, 'rb').read()).hexdigest()[:8]
SRC = {'3080': f'{R}/_dump/dump_40/map_summary_g2.csv', 'A5000': f'{R}/reports/c1_prec_261029/input/map_summary_a5k.csv'}
PREC = {'3080': f'{R}/reports/c1_prec_261029/input/map_precision_3080.csv', 'A5000': f'{R}/reports/c1_prec_261029/input/map_precision_A5000.csv'}
TRK = {'dfire_test': 'dfire_test', 'fasdd_remap': 'fasdd_clean_val_remap'}
out, log = [], []
for gen in ['3080', 'A5000']:
    m = pd.read_csv(SRC[gen]); p = pd.read_csv(PREC[gen]); mm = md5(SRC[gen]); pm = md5(PREC[gen])
    m['eval_set'] = m.track.map(TRK)
    assert m.eval_set.notna().all() and not m.duplicated(['run', 'eval_set']).any()
    j = p.merge(m[['run', 'eval_set', 'mAP50', 'mAP50_95', 'AP50_idx0_smoke', 'AP50_idx1_fire']].rename(columns={'mAP50': 'mAP50_src', 'AP50_idx0_smoke': 'AP50_smoke', 'AP50_idx1_fire': 'AP50_fire'}), on=['run', 'eval_set'], how='left', indicator=True)
    miss = j[j._merge != 'both']; extra = sorted(set(m.run) - set(p.run))
    assert (j.mAP50_src - j.mAP50).abs().max() < 1e-9, 'C1-04 mAP50 과 원출처 불일치'
    log.append(f'{gen}: ladder runs {p.run.nunique()} × eval_set 2 = {len(p)} 행, 원출처 {SRC[gen]} ({mm}) {m.run.nunique()} run {len(m)} 행, 누락 {len(miss)}, 중복 0, mAP50 C1-04 대조 일치, 원출처에만 있는 run(사다리 외) {len(extra)}: {extra}')
    j = j.drop(columns=['_merge', 'mAP50_src', 'map_source', 'map_md5']); j['generation'] = gen; j['map_source'] = SRC[gen].replace(f'{R}/', ''); j['map_md5'] = mm; j['prec_source'] = PREC[gen].replace(f'{R}/', ''); j['prec_md5'] = pm
    out.append(j)
D = pd.concat(out, ignore_index=True)
COLS = ['generation', 'run', 'det', 'arm', 'seed', 'eval_set', 'mAP50', 'mAP50_95', 'AP50_smoke', 'AP50_fire', 'precision', 'recall', 'recall_fire', 'recall_smoke', 'tp', 'fp', 'fn', 'map_source', 'map_md5', 'prec_source', 'prec_md5', 'source_path', 'md5']
D = D[COLS].sort_values(['generation', 'det', 'arm', 'seed', 'eval_set']).reset_index(drop=True)
D.to_csv('map_all_261029.csv', index=False)
# 팔(arm)별 요약: seed 평균·sd (세대 분리)
A = D.groupby(['generation', 'det', 'arm', 'eval_set']).agg(n=('seed', 'size'), mAP50_mean=('mAP50', 'mean'), mAP50_sd=('mAP50', 'std'), mAP50_95_mean=('mAP50_95', 'mean'), mAP50_95_sd=('mAP50_95', 'std'),
                                                            AP50_smoke_mean=('AP50_smoke', 'mean'), AP50_fire_mean=('AP50_fire', 'mean')).reset_index()
A.to_csv('map_by_arm_261029.csv', index=False)
with open('build_log_261029.txt', 'w') as f:
    f.write('\n'.join(log) + f'\n합계 {len(D)} 행 (3080 {int((D.generation=="3080").sum())}, A5000 {int((D.generation=="A5000").sum())}); NaN mAP50_95 {int(D.mAP50_95.isna().sum())}\n')
print('\n'.join(log)); print(len(D), 'rows; NaN mAP50_95', int(D.mAP50_95.isna().sum()))
pd.set_option('display.width', 250)
print(A[A.eval_set == 'dfire_test'].round(4).to_string(index=False))
