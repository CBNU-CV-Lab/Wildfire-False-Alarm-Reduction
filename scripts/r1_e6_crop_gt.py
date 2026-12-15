#!/usr/bin/env python
"""Fire R1 E6(문서 93 §6): V-in 학습 negative crop(= crop_manifest.csv의 kind FP, D-Fire 검출 중 GT와 매칭 안 된 것)의 GT 중첩.
대상: Base·HN3600 × WAAM·YOLOv8n × seed 3~7(20 run). train(학습)과 val(checkpoint 선택)을 따로 센다.
기준 영역 = 원래 검출 상자(pred_x1..y2, 확장 crop 전체가 아님). 같은 이미지의 모든 GT 상자(두 클래스)와 비교.
지표: 교차 면적 > 0 여부, max IoU, GT 포함률 = 교차/GT 면적(최대), 겹친 GT 클래스.
오류 유형: dup = 같은 클래스 GT와 IoU ≥ 0.5(이미 다른 검출이 매칭해 FP가 된 중복) / loc = 같은 클래스 GT와 0 < IoU < 0.5 / cls = 다른 클래스 GT와만 겹침 / bg = 어떤 GT와도 안 겹침.
GT 중첩은 crop에 실제 불·연기가 보인다는 직접 증거가 아니다(라벨 상자 기준 기하 관계일 뿐).
사용: python scripts/r1_e6_crop_gt.py → runs/analysis_r1/e6/"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, 'scripts/verify_v2'); import c3_compare as C3
OUT = 'runs/analysis_r1/e6'; os.makedirs(OUT, exist_ok=True)
GT = {}
def gt_of(path):
    if path not in GT: GT[path] = C3.load_gt([path])[os.path.basename(path)]
    return GT[path]
rows = []
for tag, st in (('', 'Base'), ('n3c3600', 'HN3600')):
    for det in ('waam', 'v8n'):
        for s in range(3, 8):
            run = f'{det}_dfireF1{tag}_s{s}_a5k'; M = pd.read_csv(f'runs/verify_v2/{run}/crop_manifest.csv'); M = M[(M.kind == 'FP') & (M.source == 'dfire')]
            for r in M.itertuples():
                g = gt_of(r.image_path); b = np.array([[r.pred_x1, r.pred_y1, r.pred_x2, r.pred_y2]], float)
                if g:
                    Q = np.array([x for _, x in g], float); cl = np.array([c for c, _ in g]); iou = C3.iou_mat(b, Q)[0]
                    x1 = np.maximum(b[0, 0], Q[:, 0]); y1 = np.maximum(b[0, 1], Q[:, 1]); x2 = np.minimum(b[0, 2], Q[:, 2]); y2 = np.minimum(b[0, 3], Q[:, 3])
                    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None); ga = (Q[:, 2] - Q[:, 0]) * (Q[:, 3] - Q[:, 1]); cont = np.where(ga > 0, inter / ga, 0)
                    ov = inter > 0; same = cl == int(r.pred_cls)
                    mi_same = iou[same].max() if same.any() else 0.0
                    typ = 'dup' if mi_same >= 0.5 else ('loc' if (ov & same).any() else ('cls' if ov.any() else 'bg'))
                    rows.append(dict(state=st, detector=det, seed=s, split=r.split, crop_id=r.crop_id, image_id=r.image_file, pred_class=r.pred_class, conf=r.pred_conf,
                                     bbox=f'{r.pred_x1:.1f},{r.pred_y1:.1f},{r.pred_x2:.1f},{r.pred_y2:.1f}', negative_label=0, image_has_gt=True,
                                     gt_overlap=bool(ov.any()), gt_overlap_fire=bool((ov & (cl == 1)).any()), gt_overlap_smoke=bool((ov & (cl == 0)).any()),
                                     max_iou=float(iou.max()), max_gt_containment=float(cont.max()), error_type=typ))
                else:
                    rows.append(dict(state=st, detector=det, seed=s, split=r.split, crop_id=r.crop_id, image_id=r.image_file, pred_class=r.pred_class, conf=r.pred_conf,
                                     bbox=f'{r.pred_x1:.1f},{r.pred_y1:.1f},{r.pred_x2:.1f},{r.pred_y2:.1f}', negative_label=0, image_has_gt=False,
                                     gt_overlap=False, gt_overlap_fire=False, gt_overlap_smoke=False, max_iou=0.0, max_gt_containment=0.0, error_type='bg_noGT'))
            print(run, len(M), flush=True)
X = pd.DataFrame(rows); X.to_csv(f'{OUT}/E6_crop.csv', index=False)
def summ(g):
    n = len(g); return pd.Series(dict(n_crops=n, overlap=int(g.gt_overlap.sum()), overlap_rate=g.gt_overlap.mean(), overlap_fire=int(g.gt_overlap_fire.sum()), overlap_smoke=int(g.gt_overlap_smoke.sum()),
                                      iou_ge_0_1=int((g.max_iou >= 0.1).sum()), iou_ge_0_3=int((g.max_iou >= 0.3).sum()), contain_ge_0_5=int((g.max_gt_containment >= 0.5).sum()),
                                      dup=int((g.error_type == 'dup').sum()), loc=int((g.error_type == 'loc').sum()), cls=int((g.error_type == 'cls').sum()),
                                      bg_inGTimage=int((g.error_type == 'bg').sum()), bg_noGT=int((g.error_type == 'bg_noGT').sum())))
S1 = X.groupby(['state', 'detector', 'seed', 'split', 'pred_class']).apply(summ).reset_index(); S1.to_csv(f'{OUT}/E6_by_run.csv', index=False)
S2 = X.groupby(['state', 'detector', 'split', 'pred_class']).apply(summ).reset_index(); S2['seeds'] = 5; S2.to_csv(f'{OUT}/E6_summary.csv', index=False)
S3 = X.groupby(['state', 'split']).apply(summ).reset_index(); S3.to_csv(f'{OUT}/E6_summary_state.csv', index=False)
pd.set_option('display.width', 250); print(S3.round(4).to_string(index=False)); print(S2[S2.split == 'train'].round(4).to_string(index=False))
