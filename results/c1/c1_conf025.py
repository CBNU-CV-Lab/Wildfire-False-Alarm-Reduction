#!/usr/bin/env python
"""걱정 4 — 고정 conf 0.25 부표. far_runs_w87.csv 의 *_alarm_025 / R_val_*_025 열만 써서 conf025/C1_02 를 만들고, 같은 c1_tables.py·c1_marginal.py 로 1B·2A/2B·C1-3·C1-4 를 재계산한다.
  학습·추론 없음. D-Fire Test·FASDD 클래스별 Recall 은 t_ref 에서만 산출돼 있어 conf 0.25 표에는 Val Recall(Overall·Fire·Smoke)만 적는다."""
import pandas as pd, numpy as np, os, shutil, subprocess, sys
F = pd.read_csv('input/far_runs_w87.csv')
EV = [('Places365 exVolc', 'p365ex', 36400), ('FASDD-UAV val(무화재)', 'fasdd', 3995), ('D-Fire Test(무화재)', 'dtest', 2005), ('SkyFinder600v2', 'sky', 30511), ('COCO probe gprobe3000', 'coco', 3000)]
m = []
for r in F.to_dict('records'):
    for name, k, n in EV:
        a = r.get(f'{k}_alarm_025')
        m.append(dict(run_id=r['run'], generation='A5000', detector=r['det'], seed=r['seed'], train_arm=r['tag'], protocol='imageFAR_conf025', eval_set=name, eval_n_nonfire=n, fa_image_count=a,
                      far_pct=None if pd.isna(a) else round(100 * a / n, 4), fp_boxes=None, recall_fire=None, recall_smoke=None, val_recall_overall=r['R_val_025'], val_recall_fire=r['R_val_fire_025'], val_recall_smoke=r['R_val_smoke_025'],
                      sky_camera_far=r.get('sky_camfar_025') if k == 'sky' else None, selected_threshold=0.25, baseline_run_id=f"{r['det']}_dfireF1_s{r['seed']}_a5k", far_source='far_runs_w87.csv(conf 0.25 열)'))
M = pd.DataFrame(m); M.to_csv('conf025/C1_02_run_level_metrics_a5k.csv', index=False)
# 같은 스크립트 복사 후 Test Recall 결측 처리만 패치
for s in ('c1_tables.py', 'c1_marginal.py'):
    t = open(s).read().replace("if t is not None and tb is not None:", "if t is not None and tb is not None and not pd.isna(t.recall_fire):")
    open('conf025/' + s, 'w').write(t)
for s in ('c1_marginal.py', 'c1_tables.py'): subprocess.run([sys.executable, '-I', s], cwd='conf025', check=True, capture_output=True)
# Val Recall @0.25 (고정 conf 에서는 arm 마다 Recall 이 달라지므로 같이 적는다)
P = M[M.eval_set == 'Places365 exVolc']; key = {(r.detector, r.train_arm, r.seed): r for r in P.itertuples()}
rows = []
for det, lab in (('waam', 'WAAM'), ('v8n', 'YOLOv8n')):
    for k, L in (('G', [100, 250, 300, 500, 1000, 2000, 3600, 5000, 7000, 10000]), ('S', [250, 500, 1000, 2000, 3600]), ('DUP', [250, 500, 1000, 2000, 3600, 5000]), ('DUPP', [2000, 3600]), ('DUPR', [2000, 3600]), ('O', [1000]), ('NH', [1000]), ('GH', [1000]), ('CLH', [1000]), ('CLR', [1000])):
        for n in L:
            arm = {'G': f'nGc{n}', 'S': f'n3c{n}', 'DUP': f'ndup{n}', 'DUPP': f'ndupp{n}', 'DUPR': f'ndupr{n}', 'O': 'nOc1000', 'NH': 'nNH1000', 'GH': 'nGH1000', 'CLH': 'nCLH1000', 'CLR': 'nCLR1000'}[k]
            far, red, dro, drf, drs, ss = [], [], [], [], [], []
            for s in (3, 4, 5, 6, 7):
                r, b = key.get((det, arm, s)), key.get((det, 'base', s))
                if r is None or b is None: continue
                ss.append(s); far.append(r.far_pct); red.append(100 * (1 - r.far_pct / b.far_pct))
                dro.append(100 * (r.val_recall_overall - b.val_recall_overall)); drf.append(100 * (r.val_recall_fire - b.val_recall_fire)); drs.append(100 * (r.val_recall_smoke - b.val_recall_smoke))
            if len(far) < 2: continue
            rows.append(dict(detector=lab, arm=k, n_added=n, seeds=' '.join(map(str, ss)), FAR025_mean=round(np.mean(far), 2), FAR025_sd=round(np.std(far, ddof=1), 2), reduction025_pct=round(np.mean(red), 1), reduction025_sd=round(np.std(red, ddof=1), 1),
                             dR_val_overall_pp=round(np.mean(dro), 2), dR_val_fire_pp=round(np.mean(drf), 2), dR_val_smoke_pp=round(np.mean(drs), 2), min_dR_val_pp=round(min(min(drf), min(drs)), 2)))
    b = [key[(det, 'base', s)] for s in (3, 4, 5, 6, 7)]
    rows.insert(len([x for x in rows if x['detector'] == lab]) - len([x for x in rows if x['detector'] == lab]) if False else next(i for i, x in enumerate(rows) if x['detector'] == lab),
                dict(detector=lab, arm='Base', n_added=0, seeds='3 4 5 6 7', FAR025_mean=round(np.mean([x.far_pct for x in b]), 2), FAR025_sd=round(np.std([x.far_pct for x in b], ddof=1), 2), reduction025_pct=0.0, reduction025_sd=0.0,
                     dR_val_overall_pp=0.0, dR_val_fire_pp=0.0, dR_val_smoke_pp=0.0, min_dR_val_pp=0.0, R_val_overall=round(np.mean([x.val_recall_overall for x in b]), 4)))
T = pd.DataFrame(rows); T.to_csv('conf025/C1_1B_conf025_scale_recall_table.csv', index=False)
pd.set_option('display.width', 250); print(T.to_string(index=False))
