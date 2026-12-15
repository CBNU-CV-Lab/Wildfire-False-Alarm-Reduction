#!/usr/bin/env python
"""Fire R1 E4(문서 93 §4): FASDD-UAV Val(0↔1 리맵) smoke 미탐의 이미지·크기 분석. 새 추론 없음.
대상: Base × WAAM·YOLOv8n × seed 3~7, DEF(c ≥ 0.25) / D / V-ext(C3_04_final_config_261018s67.json 운용점).
GT 매칭: c3_compare.py의 load_gt·SetData·gscore와 같은 규칙(클래스 일치, IoU ≥ 0.5, conf 내림차순 탐욕 매칭)을 그대로 import해 쓴다.
단계 1 (--bins): DEF smoke TP GT(10 run 합침)의 정규화 면적 a = w·h/(W·H) 3분위 경계를 계산해 E4_size_bins.json에 먼저 기록(미탐 결과 계산 전).
단계 2 (기본): 경계 파일을 읽어 이미지·객체 단위 결과를 낸다. 검증: run별 smoke 추가 FN(개수 차)이 C3_05_results_by_seed_261018s67.csv fasdd_addFN_smoke와 같아야 한다.
사용: python scripts/r1_e4_fasdd_smoke.py --bins ; python scripts/r1_e4_fasdd_smoke.py"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, 'scripts/verify_v2'); import c3_compare as C3
ap = argparse.ArgumentParser(); ap.add_argument('--bins', action='store_true'); A = ap.parse_args()
OUT = 'runs/analysis_r1/e4'; os.makedirs(OUT, exist_ok=True)
CFG = json.load(open('runs/analysis_62/C3_04_final_config_261018s67.json'))['per_run_cond']
C305 = pd.read_csv('runs/analysis_62/C3_05_results_by_seed_261018s67.csv').set_index(['run', 'cond'])
imgs = C3.fasdd_images(); G = C3.load_gt(imgs, C3.FASDD_MAP)
from PIL import Image
WH = {}
for p in imgs:
    with Image.open(p) as im: WH[os.path.basename(p)] = im.size
fasneg = set(os.path.basename(l) for l in imgs if os.path.basename(l).startswith('neither'))
def match_gt(sd, keep):
    """keep → {image_file: {gt_j: pred_row}} (c3_compare.SetData.match_img와 같은 순서·규칙, GT 번호까지 반환)"""
    out = {}
    for k, (s, e, gcls, M) in enumerate(sd.imgs):
        if gcls is None or not keep[s:e].any(): continue
        used = np.zeros(len(gcls), dtype=bool); m = {}
        for i in range(e - s):
            if not keep[s + i]: continue
            cand = (gcls == sd.cls[s + i]) & ~used
            if cand.any():
                j = np.flatnonzero(cand)[np.argmax(M[i, cand])]
                if M[i, j] >= C3.IOU: used[j] = True; m[int(j)] = s + i
        out[sd.files[s]] = m
    return out
def load(run):
    p = pd.read_parquet(f'{C3.R}/{run}/eval/fasdd_clean_val_remap_c10/per_box.parquet', columns=C3.PCOLS); p = p[(p.row_type == 'pred') & (p.pred_conf >= C3.C0)].copy()
    p['pred_idx'] = p.pred_idx.astype(int); p['pred_cls'] = p.pred_cls.astype(int)
    q = pd.read_parquet(f'{C3.V2}/{run}/scores_ext_fasdd_clean_val_remap_c10.parquet', columns=['image_path', 'pred_idx', 'v'])
    m = p.merge(q, on=['image_path', 'pred_idx'], how='left', validate='one_to_one'); assert m.v.notna().all(); p['v_ext'] = m.v.values
    return C3.SetData(p, G, fasneg, len(fasneg))
RUNS = [(d, s, f'{d}_dfireF1_s{s}_a5k') for d in ('waam', 'v8n') for s in range(3, 8)]
area = lambda f, b: (b[2] - b[0]) * (b[3] - b[1]) / (WH[f][0] * WH[f][1])
if A.bins:
    a = []
    for d, s, run in RUNS:
        sd = load(run); mg = match_gt(sd, np.ones(sd.n, dtype=bool))
        for f, m in mg.items():
            for j in m:
                c, b = G[f][j]
                if c == 0: a.append(area(f, b))
    q = np.quantile(a, [1 / 3, 2 / 3]).tolist()
    json.dump(dict(created=time.strftime('%F %T'), rule='DEF smoke TP GT 정규화 면적(10 run 합침) 3분위', n=len(a), q33=q[0], q67=q[1],
                   bins=['small: a < q33', 'medium: q33 ≤ a < q67', 'large: a ≥ q67']), open(f'{OUT}/E4_size_bins.json', 'w'), indent=1)
    print('bins', len(a), q); sys.exit()
B = json.load(open(f'{OUT}/E4_size_bins.json')); q33, q67 = B['q33'], B['q67']
binof = lambda a: 'small' if a < q33 else ('medium' if a < q67 else 'large')
IMG, OBJ, CHK = [], [], []
for d, s, run in RUNS:
    sd = load(run); keepD = sd.c >= CFG[f'{run}|D']['t']; cv = CFG[f'{run}|Vext']; keepV = C3.gscore(sd, 'Vext', None, cv['u_d']) >= cv['t']
    keep0 = np.ones(sd.n, dtype=bool); M0, MD, MV = match_gt(sd, keep0), match_gt(sd, keepD), match_gt(sd, keepV)
    r0, rD, rV = sd.evaluate(keep0), sd.evaluate(keepD), sd.evaluate(keepV)
    for meth, r, key in (('D', rD, 'D'), ('V-ext', rV, 'Vext')):
        CHK.append((run, meth, r0['TP_smoke'] - r['TP_smoke'], int(C305.loc[(run, key), 'fasdd_addFN_smoke'])))
    kept_files = {m: set(sd.files[k]) for m, k in (('DEF', keep0), ('D', keepD), ('V-ext', keepV))}
    for f, gts in G.items():
        sm = [j for j, (c, _) in enumerate(gts) if c == 0]; fi = [j for j, (c, _) in enumerate(gts) if c == 1]
        if not sm: continue
        tp = {m: sum(1 for j in M.get(f, {}) if gts[j][0] == 0) for m, M in (('DEF', M0), ('D', MD), ('V-ext', MV))}
        IMG.append(dict(detector=d, seed=s, image_id=f, smoke_only=not fi, n_smoke_gt=len(sm), DEF_smoke_TP=tp['DEF'], D_smoke_TP=tp['D'], Vext_smoke_TP=tp['V-ext'],
                        D_alarm=f in kept_files['D'], Vext_alarm=f in kept_files['V-ext'],
                        D_lastTP_removed=tp['DEF'] > 0 and tp['D'] == 0, Vext_lastTP_removed=tp['DEF'] > 0 and tp['V-ext'] == 0))
        for j in sm:
            a = area(f, gts[j][1]); d0 = j in M0.get(f, {})
            OBJ.append(dict(detector=d, seed=s, image_id=f, gt_id=j, smoke_only=not fi, area_norm=a, size_bin=binof(a), DEF_TP=d0,
                            D_addFN=d0 and j not in MD.get(f, {}), Vext_addFN=d0 and j not in MV.get(f, {}),
                            D_newTP=(not d0) and j in MD.get(f, {}), Vext_newTP=(not d0) and j in MV.get(f, {})))
bad = [x for x in CHK if x[2] != x[3]]; print('검증(smoke 추가 FN 개수, C3_05 대비)', len(CHK), '건 불일치', len(bad), bad[:4]); assert not bad
I = pd.DataFrame(IMG); O = pd.DataFrame(OBJ); I.to_csv(f'{OUT}/E4_image.csv', index=False); O.to_csv(f'{OUT}/E4_object.csv', index=False)
rows = []
for (d, s), g in I[I.smoke_only & (I.DEF_smoke_TP > 0)].groupby(['detector', 'seed']):
    for m, k in (('D', 'D'), ('V-ext', 'Vext')):
        lr = g[f'{k}_lastTP_removed']; rows.append(dict(level='image', detector=d, seed=s, method=m, denom=len(g), lastTP_removed=int(lr.sum()), rate=lr.mean(),
                                                     removed_alarm_kept=int((lr & g[f'{k}_alarm']).sum()), removed_alarm_gone=int((lr & ~g[f'{k}_alarm']).sum())))
for (d, s, b), g in O[O.DEF_TP].groupby(['detector', 'seed', 'size_bin']):
    for m, k in (('D', 'D'), ('V-ext', 'Vext')):
        rows.append(dict(level=f'object_{b}', detector=d, seed=s, method=m, denom=len(g), addFN=int(g[f'{k}_addFN'].sum()), rate=g[f'{k}_addFN'].mean()))
for (d, s), g in O[O.DEF_TP].groupby(['detector', 'seed']):
    for m, k in (('D', 'D'), ('V-ext', 'Vext')):
        rows.append(dict(level='object_all', detector=d, seed=s, method=m, denom=len(g), addFN=int(g[f'{k}_addFN'].sum()), rate=g[f'{k}_addFN'].mean(),
                         newTP=int(O[(O.detector == d) & (O.seed == s)][f'{k}_newTP'].sum())))
S = pd.DataFrame(rows); S.to_csv(f'{OUT}/E4_by_seed.csv', index=False)
M = S.groupby(['level', 'detector', 'method']).agg(denom_mean=('denom', 'mean'), lastTP_removed_mean=('lastTP_removed', 'mean'), addFN_mean=('addFN', 'mean'),
                                                   rate_mean=('rate', 'mean'), rate_min=('rate', 'min'), rate_max=('rate', 'max'),
                                                   alarm_kept_mean=('removed_alarm_kept', 'mean'), alarm_gone_mean=('removed_alarm_gone', 'mean')).reset_index()
M.to_csv(f'{OUT}/E4_summary.csv', index=False); pd.set_option('display.width', 220); print(M.round(4).to_string(index=False))
