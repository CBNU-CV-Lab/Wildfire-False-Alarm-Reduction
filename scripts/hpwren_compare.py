#!/usr/bin/env python
"""문서 90 외부 확인 평가 판정 — HPWREN FIgLib 발화 전 프레임(무화재) 오경보율. 결과 열람 전 등록(2026-10-29 밤).
입력: runs/detect/runs/<run>/eval/hpwren_pre_c10/per_box.parquet(conf 0.10 캐시), t_ref = runs/analysis_43/far_runs_w87.csv(run별, 변경 없음), 제외 프레임 = data/hpwren/exclude_frames.txt(dHash≤4 육안 확정 동일 이미지; 없으면 0).
단위: 카메라(시퀀스 폴더) 평균 FAR = 주 지표(프레임 간 근접중복이 많아 이미지 합산은 참고). FAR(cam) = conf ≥ t_ref 검출이 있는 프레임 / 프레임 수.
대비(블록 10 = det × seed 3~7, 로그비 평균, 90% t CI, band [1/1.15, 1.15] = [−13.0%, +15%]; 판정 = 차이/동등/미결):
  E1 G3600 − Base, E2 S3600 − Base, E3 G3600 − S3600 (등록), E4 G1000 − Base, E5 O1000 − Base (참고). detector별 블록 5 = 보조. conf 0.25 고정 = 참고.
문장 규칙: Places365 등록 판정과 같은 부호·판정이면 "미열람 외부 무화재 자료에서도 성립", 아니면 "성립하지 않음"을 그대로 적는다. 결과에 맞춰 모델·문턱을 바꾸지 않는다.
사용: python scripts/hpwren_compare.py --out runs/analysis_43/hpwren90"""
import argparse, os, math, json, glob
import numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument('--out', default='runs/analysis_43/hpwren90'); ap.add_argument('--exclude', default='data/hpwren/exclude_frames.txt'); A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)
EX = set(l.strip() for l in open(A.exclude) if l.strip()) if os.path.exists(A.exclude) else set()
FR = pd.read_csv('data/hpwren/hpwren_frames.csv')[['path', 'camera']]; FR['image_file'] = FR.path.str.split('/').str[-1]
FR = FR[~FR.path.isin(EX)]; CAMS = FR.groupby('camera').size(); NIMG = len(FR)
T = pd.read_csv('runs/analysis_43/far_runs_w87.csv').set_index('run')
ARM = {'base': 'Base', 'nGc1000': 'G1000', 'nGc3600': 'G3600', 'n3c3600': 'S3600', 'nOc1000': 'O1000'}
rows = []
for pq in sorted(glob.glob('runs/detect/runs/*_a5k/eval/hpwren_pre_c10/per_box.parquet')):
    run = pq.split('/')[3]
    if run not in T.index or T.loc[run, 'tag'] not in ARM: continue
    d = pd.read_parquet(pq, columns=['image_path', 'image_file', 'pred_conf', 'row_type']); d = d[d.row_type == 'pred']
    d['camera'] = d.image_path.str.split('/').str[-2]; d = d[~d.image_path.isin(EX)]
    for lab, thr in [('t', float(T.loc[run, 't_ref'])), ('025', 0.25)]:
        al = d[d.pred_conf >= thr].groupby(['camera', 'image_file']).size().reset_index().groupby('camera').size()
        far_img = al.sum() / NIMG; far_cam = float(np.mean([al.get(c, 0) / n for c, n in CAMS.items()]))
        rows.append(dict(run=run, det=T.loc[run, 'det'], arm=ARM[T.loc[run, 'tag']], seed=int(T.loc[run, 'seed']), op=lab, t=thr, n_img=NIMG, n_cam=len(CAMS), alarm=int(al.sum()), far_img=far_img, far_cam=far_cam))
R = pd.DataFrame(rows); R.to_csv(f'{A.out}/hpwren_runs.csv', index=False)
TT = {4: 2.132, 9: 1.833, 5: 2.015, 8: 1.860, 7: 1.895, 6: 1.943, 3: 2.353}
def contrast(a, b, metric, op, dets=('waam', 'v8n')):
    v = []
    for det in dets:
        for s in range(3, 8):
            x = R[(R.det == det) & (R.arm == a) & (R.seed == s) & (R.op == op)][metric]; y = R[(R.det == det) & (R.arm == b) & (R.seed == s) & (R.op == op)][metric]
            if len(x) and len(y) and float(x.iloc[0]) > 0 and float(y.iloc[0]) > 0: v.append(math.log(float(x.iloc[0]) / float(y.iloc[0])))
    if len(v) < 3: return None
    m = float(np.mean(v)); h = TT[len(v) - 1] * float(np.std(v, ddof=1)) / math.sqrt(len(v)); p = lambda z: 100 * (math.exp(z) - 1)
    lo, hi = p(m - h), p(m + h); ver = '차이' if (hi < -13.0 or lo > 15.0) else ('동등' if (lo >= -13.0 and hi <= 15.0) else '미결')
    return dict(pct=p(m), lo=lo, hi=hi, n=len(v), n_neg=sum(x < 0 for x in v), n_pos=sum(x > 0 for x in v), verdict=ver)
CON = [('E1', 'G3600', 'Base', True), ('E2', 'S3600', 'Base', True), ('E3', 'G3600', 'S3600', True), ('E4', 'G1000', 'Base', False), ('E5', 'O1000', 'Base', False)]
out = []
for cid, a, b, reg in CON:
    for metric in ['far_cam', 'far_img']:
        for op in ['t', '025']:
            for dets, scope in [(('waam', 'v8n'), 'pooled'), (('waam',), 'waam'), (('v8n',), 'v8n')]:
                c = contrast(a, b, metric, op, dets)
                if c: out.append(dict(id=cid, contrast=f'{a} − {b}', registered=reg and metric == 'far_cam' and op == 't' and scope == 'pooled', metric=metric, op=op, scope=scope, **c))
C = pd.DataFrame(out); C.to_csv(f'{A.out}/hpwren_contrasts.csv', index=False)
L = [f'# HPWREN 외부 확인 평가 (문서 90) — 프레임 {NIMG} · 카메라 {len(CAMS)} · 제외 {len(EX)} · run {R.run.nunique()}', '',
     '## arm × detector 평균 (t_ref; 괄호 = conf 0.25) FAR %: 카메라 평균 / 이미지 합산']
for (det, arm), g in R[R.op == 't'].groupby(['det', 'arm']):
    g2 = R[(R.op == '025') & (R.det == det) & (R.arm == arm)]
    L.append(f'[{det:4s}] {arm:6s} n={len(g)} cam {100*g.far_cam.mean():.2f} ({100*g2.far_cam.mean():.2f}) | img {100*g.far_img.mean():.2f} ({100*g2.far_img.mean():.2f}) | alarm {g.alarm.mean():.0f}')
L += ['', '## 대비 (로그비 %, 90% CI, 판정; 등록 = far_cam @ t_ref, pooled 블록 10)']
for _, r in C.iterrows():
    L.append(f"{r.id} {r.contrast:16s} {'[등록]' if r.registered else '[참고]'} {r.metric:7s} @{r.op:3s} {r.scope:6s} n={r.n:2d} {r.pct:+6.1f}% [{r.lo:+6.1f}, {r.hi:+6.1f}] {r.n_neg}/{r.n} 음수 → {r.verdict}")
open(f'{A.out}/hpwren_report.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
