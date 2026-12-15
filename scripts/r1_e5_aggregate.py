#!/usr/bin/env python
"""Fire R1 E5 집계(문서 93 §5, 결과 열람 전 작성). HPWREN 발화 전 프레임(문서 90 정의: 제외 프레임 뺀 111대·4,428장).
C1: G3600(nGc3600) vs DUP3600(ndup3600), 2 det × seed 3~7, 문턱 t_ref(far_runs_w87.csv). 참고 conf 0.25.
C3: Base·HN3600(n3c3600) × 2 det × seed 3~7, D vs V-ext, 기존 C3 운용점(C3_04_final_config_261018s67.json):
    후보 = DEF(c ≥ 0.25); D 경보 = c ≥ t_D; V-ext 점수 g = inf(c ≥ u) 또는 c·v, 경보 = g ≥ t_V. DEF는 참고로 함께 낸다.
경보 = 프레임에 남은 상자 ≥ 1. FAR_cam = 카메라별 경보 프레임 비율의 카메라 평균(주), FAR_img = 프레임 합산(참고).
차이 = B − A(C1: G3600 − DUP3600, C3: V-ext − D), %p와 상대 변화(%, A가 0이면 NA). 카메라: seed 평균 차이로 개선(<0)·동일(=0)·악화(>0) 수, 중앙값·IQR.
검증: G3600·Base·S3600의 t_ref/0.25 값이 문서 91 hpwren_runs.csv와 같아야 한다(다르면 중단).
사용: python scripts/r1_e5_aggregate.py --out runs/analysis_r1/e5"""
import argparse, os, json, glob
import numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument('--out', default='runs/analysis_r1/e5'); A = ap.parse_args(); os.makedirs(A.out, exist_ok=True)
EXF = 'data/hpwren/exclude_frames.txt'; EX = set(l.strip() for l in open(EXF) if l.strip())
FR = pd.read_csv('data/hpwren/hpwren_frames.csv')[['path', 'camera']]; FR = FR[~FR.path.isin(EX)].reset_index(drop=True)
FR['image_file'] = FR.path.str.split('/').str[-1]; CAMS = FR.groupby('camera').size(); NIMG = len(FR)
T = pd.read_csv('runs/analysis_43/far_runs_w87.csv').set_index('run')
CFG = json.load(open('runs/analysis_62/C3_04_final_config_261018s67.json'))['per_run_cond']
OLD = pd.read_csv('runs/analysis_43/hpwren90/hpwren_runs.csv')
def load(run):
    d = pd.read_parquet(f'runs/detect/runs/{run}/eval/hpwren_pre_c10/per_box.parquet'); d = d[d.row_type == 'pred'].copy()
    d['camera'] = d.image_path.str.split('/').str[-2]; d = d[~d.image_path.isin(EX)]; d['pred_idx'] = d.pred_idx.astype(int); return d
def frames(d, keep):  # 경보 프레임 집합 → 전체 프레임 표
    al = set(map(tuple, d.loc[keep, ['camera', 'image_file']].drop_duplicates().values))
    f = FR[['camera', 'image_file']].copy(); f['alarm'] = [ (c, i) in al for c, i in zip(f.camera, f.image_file)]; return f
rows_f = []
def add(f, **k):
    g = f.copy()
    for a, b in k.items(): g[a] = b
    rows_f.append(g)
for det in ('waam', 'v8n'):
    for s in range(3, 8):
        for tag, cond in (('nGc3600', 'G3600'), ('ndup3600', 'DUP3600')):
            run = f'{det}_dfireF1{tag}_s{s}_a5k'; d = load(run); t = float(T.loc[run, 't_ref'])
            add(frames(d, d.pred_conf >= t), comparison='C1', detector=det, condition=cond, seed=s, method='t_ref', run=run, thr=t)
            add(frames(d, d.pred_conf >= 0.25), comparison='C1', detector=det, condition=cond, seed=s, method='conf025', run=run, thr=0.25)
        for tag, cond in (('', 'Base'), ('n3c3600', 'HN3600')):
            run = f'{det}_dfireF1{tag}_s{s}_a5k'; d = load(run)
            v = pd.read_parquet(f'runs/verify_v2/{run}/scores_ext_hpwren_pre_c10.parquet', columns=['image_path', 'pred_idx', 'v']); v['pred_idx'] = v.pred_idx.astype(int)
            d = d.merge(v, on=['image_path', 'pred_idx'], how='left'); c = d.pred_conf.values; cand = c >= 0.25
            assert not d.loc[cand, 'v'].isna().any(), f'v 누락 {run}'
            tD = CFG[f'{run}|D']['t']; cv = CFG[f'{run}|Vext']; g = np.where(c >= cv['u_d'], np.inf, c * d.v.fillna(0).values)
            add(frames(d, cand), comparison='C3', detector=det, condition=cond, seed=s, method='DEF', run=run, thr=0.25)
            add(frames(d, cand & (c >= tD)), comparison='C3', detector=det, condition=cond, seed=s, method='D', run=run, thr=tD)
            add(frames(d, cand & (g >= cv['t'])), comparison='C3', detector=det, condition=cond, seed=s, method='V-ext', run=run, thr=cv['t'])
F = pd.concat(rows_f, ignore_index=True); F.to_csv(f'{A.out}/E5_frame.csv', index=False)
K = ['comparison', 'detector', 'condition', 'seed', 'method', 'run', 'thr']
C = F.groupby(K + ['camera']).agg(n_frames=('alarm', 'size'), n_alarms=('alarm', 'sum')).reset_index(); C['rate'] = C.n_alarms / C.n_frames
C.to_csv(f'{A.out}/E5_camera.csv', index=False)
R = C.groupby(K).agg(far_cam=('rate', 'mean'), alarms=('n_alarms', 'sum'), n_img=('n_frames', 'sum'), n_cam=('camera', 'size')).reset_index(); R['far_img'] = R.alarms / R.n_img
R.to_csv(f'{A.out}/E5_runs.csv', index=False)
# 검증: 문서 91 값 재현
chk = []
for _, r in R[R.method.isin(['t_ref', 'conf025', 'DEF'])].iterrows():
    if r.condition not in ('G3600', 'Base', 'HN3600'): continue
    op = 't' if r.method == 't_ref' else '025'; o = OLD[(OLD.run == r.run) & (OLD.op == op)]
    if r.method == 'DEF' or len(o) == 0: continue
    chk.append((r.run, op, int(r.alarms), int(o.alarm.iloc[0]), abs(r.far_cam - o.far_cam.iloc[0])))
bad = [x for x in chk if x[2] != x[3] or x[4] > 1e-12]
print(f'검증(문서 91 hpwren_runs.csv 재현): {len(chk)}건 중 불일치 {len(bad)}', bad[:3]); assert not bad and len(chk) >= 20
# 대비
out = []; cam_rows = []
for comp, a, b, meths in (('C1', 'DUP3600', 'G3600', ['t_ref', 'conf025']), ('C3', 'D', 'V-ext', None)):
    groups = [('t_ref', None), ('conf025', None)] if comp == 'C1' else [(None, 'Base'), (None, 'HN3600')]
    for meth, state in groups:
        for dets in (('waam',), ('v8n',), ('waam', 'v8n')):
            if comp == 'C1': X = R[(R.comparison == 'C1') & (R.method == meth) & R.detector.isin(dets)]; ka = X[X.condition == a]; kb = X[X.condition == b]
            else: X = R[(R.comparison == 'C3') & (R.condition == state) & R.detector.isin(dets)]; ka = X[X.method == a]; kb = X[X.method == b]
            m = ka[['detector', 'seed', 'far_cam', 'far_img']].merge(kb[['detector', 'seed', 'far_cam', 'far_img']], on=['detector', 'seed'], suffixes=('_A', '_B'))
            for col in ('far_cam', 'far_img'):
                dA, dB = m[f'{col}_A'], m[f'{col}_B']
                rel = np.where(dA > 0, (dB - dA) / dA * 100, np.nan)
                out.append(dict(comparison=comp, A=a, B=b, op=meth or 'C3', state=state or '-', detectors='+'.join(dets), metric=col, n_blocks=len(m),
                                A_mean=dA.mean(), B_mean=dB.mean(), diff_pp_mean=(dB - dA).mean() * 100, rel_pct_mean=np.nanmean(rel) if np.isfinite(rel).any() else np.nan,
                                per_block=';'.join(f'{d}s{s}:{x*100:.2f}->{y*100:.2f}' for d, s, x, y in zip(m.detector, m.seed, dA, dB))))
            # 카메라별: seed(·det) 평균 차이
            if comp == 'C1': CA = C[(C.comparison == 'C1') & (C.method == meth) & C.detector.isin(dets)]; ca = CA[CA.condition == a]; cb = CA[CA.condition == b]
            else: CA = C[(C.comparison == 'C3') & (C.condition == state) & C.detector.isin(dets)]; ca = CA[CA.method == a]; cb = CA[CA.method == b]
            mm = ca[['detector', 'seed', 'camera', 'rate']].merge(cb[['detector', 'seed', 'camera', 'rate']], on=['detector', 'seed', 'camera'], suffixes=('_A', '_B'))
            dc = (mm.rate_B - mm.rate_A).groupby(mm.camera).mean() * 100
            cam_rows.append(dict(comparison=comp, A=a, B=b, op=meth or 'C3', state=state or '-', detectors='+'.join(dets), n_cam=len(dc),
                                 improved=int((dc < 0).sum()), same=int((dc == 0).sum()), worse=int((dc > 0).sum()),
                                 median_pp=float(dc.median()), q1_pp=float(dc.quantile(.25)), q3_pp=float(dc.quantile(.75)), min_pp=float(dc.min()), max_pp=float(dc.max())))
S = pd.DataFrame(out); S.to_csv(f'{A.out}/E5_summary.csv', index=False)
CS = pd.DataFrame(cam_rows); CS.to_csv(f'{A.out}/E5_camera_summary.csv', index=False)
print(S[S.metric == 'far_cam'][['comparison', 'op', 'state', 'detectors', 'n_blocks', 'A_mean', 'B_mean', 'diff_pp_mean', 'rel_pct_mean']].to_string(index=False))
print(CS[['comparison', 'op', 'state', 'detectors', 'n_cam', 'improved', 'same', 'worse', 'median_pp', 'q1_pp', 'q3_pp']].to_string(index=False))
