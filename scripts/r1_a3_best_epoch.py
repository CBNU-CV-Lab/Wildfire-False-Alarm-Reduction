#!/usr/bin/env python
"""Fire R1 A3: 기존 run 등록부(C1_01_run_registry.csv)에 best epoch를 붙인다. 새 학습 없음.
best epoch = ultralytics 기본 checkpoint 선정 규칙(fitness = 0.1·mAP50(B) + 0.9·mAP50-95(B), D-Fire Val, 최대인 epoch → best.pt)을 results.csv에서 다시 찾은 값.
optimizer update는 등록부의 추정값(nbs 64 / batch 16 = 4 미니배치마다 1회 누적 갱신 가정)이며 실제 갱신 기록이 아니다.
사용: python scripts/r1_a3_best_epoch.py <registry.csv> → runs/analysis_r1/a3/A3_run_registry_best.csv"""
import os, sys, pandas as pd
os.makedirs('runs/analysis_r1/a3', exist_ok=True)
G = pd.read_csv(sys.argv[1]); out = []
for r in G.itertuples():
    p = f'runs/detect/runs/{r.run_id}/results.csv'; d = dict(run_id=r.run_id, results_csv=os.path.exists(p))
    if d['results_csv']:
        x = pd.read_csv(p); x.columns = [c.strip() for c in x.columns]
        f = 0.1 * x['metrics/mAP50(B)'] + 0.9 * x['metrics/mAP50-95(B)']; i = int(f.idxmax())
        d.update(epochs_logged=len(x), best_epoch=int(x.loc[i, 'epoch']), best_fitness=float(f.max()), best_mAP50=float(x.loc[i, 'metrics/mAP50(B)']), best_mAP50_95=float(x.loc[i, 'metrics/mAP50-95(B)']),
                 train_time_s=float(x['time'].iloc[-1]) if 'time' in x else None)
    out.append(d)
O = G.merge(pd.DataFrame(out), on='run_id', how='left'); O.to_csv('runs/analysis_r1/a3/A3_run_registry_best.csv', index=False)
print(len(O), 'runs | results.csv 있음', int(O.results_csv.sum()), '| epochs_run == epochs_logged', int((O.epochs_run == O.epochs_logged).sum()))
print(O[O.generation == 'A5000'].groupby(['detector', 'train_arm']).agg(n=('run_id', 'size'), epochs=('epochs_run', 'mean'), best_ep=('best_epoch', 'mean'), it=('batch_iterations', 'mean')).round(1).to_string())
