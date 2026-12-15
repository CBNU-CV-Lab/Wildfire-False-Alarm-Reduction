#!/usr/bin/env python
"""Fire R1 E5(문서 93 §5): 기존 V-ext verifier(V_ext.pt)로 HPWREN 발화 전 프레임 후보(hpwren_pre_c10, conf>=0.10)를 점수화.
v2.py(345e5ed3)의 score()를 그대로 쓰고 SCORE_SETS만 바꾼다(코드 수정 없음). 산출 = runs/verify_v2/<run>/scores_ext_hpwren_pre_c10.parquet
--check: 기존 scores_ext_dfire_val_c10.parquet 를 임시 폴더에 다시 계산해 기존 파일과 같은지 비교(같은 장비·같은 코드 재현 확인)."""
import sys, os, argparse, tempfile, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'verify_v2')); import v2
ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True); ap.add_argument('--device', default='cpu'); ap.add_argument('--workers', type=int, default=8); ap.add_argument('--check', action='store_true'); a = ap.parse_args()
A = argparse.Namespace(run=a.run, variant='ext', tag=None, device=a.device, workers=a.workers)
if a.check:
    tmp = tempfile.mkdtemp(prefix='r1chk_'); os.makedirs(f'{tmp}/{a.run}'); os.symlink(os.path.abspath(f'{v2.V2}/{a.run}/V_ext.pt'), f'{tmp}/{a.run}/V_ext.pt')
    old = v2.V2; v2.V2 = tmp; v2.SCORE_SETS = ['dfire_val_c10']; v2.score(A); v2.V2 = old
    x = pd.read_parquet(f'{old}/{a.run}/scores_ext_dfire_val_c10.parquet'); y = pd.read_parquet(f'{tmp}/{a.run}/scores_ext_dfire_val_c10.parquet')
    d = np.abs(x.v.values - y.v.values); print(f'CHECK {a.run} rows {len(x)}/{len(y)} max|dv| {np.nanmax(d):.2e} n(|dv|>1e-6) {(d > 1e-6).sum()}')
else:
    v2.SCORE_SETS = ['hpwren_pre_c10']; v2.score(A)
