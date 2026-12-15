#!/usr/bin/env python
"""E2 회귀 확인: τ_fire = τ_smoke = 기존 C3 공통 임계값을 넣으면 r1_e2_classthr.py 평가 경로가 C3_05(기존) 경보 수·Recall을 그대로 내는지 본다."""
import json, sys, numpy as np, pandas as pd
sys.path.insert(0, 'scripts/verify_v2'); import c3_compare as C3
CFG = json.load(open('runs/analysis_62/C3_04_final_config_261018s67.json'))['per_run_cond']
C305 = pd.read_csv('runs/analysis_62/C3_05_results_by_seed_261018s67.csv').set_index(['run', 'cond'])
meta = C3.load_meta(); G = C3.gt_all(C3.excluded_test('waam_dfireF1_s3_a5k')); bad = 0; n = 0
for tag in ('', 'n3c3600'):
    for det in ('waam', 'v8n'):
        for s in range(3, 8):
            run = f'{det}_dfireF1{tag}_s{s}_a5k'; S = C3.load_run(run, G, meta, variants=('ext',))
            for meth, key in (('D', 'D'), ('V-ext', 'Vext')):
                cf = CFG[f'{run}|{key}']; t = cf['t']
                for k in ('dtest', 'fasdd', 'p365'):
                    sd = S[k]; g = sd.c.copy() if meth == 'D' else np.where(sd.c >= cf['u_d'], np.inf, sd.c * sd.v_ext)
                    keep = ((sd.cls == 1) & (g >= t)) | ((sd.cls == 0) & (g >= t)); r = sd.evaluate(keep); o = C305.loc[(run, key)]; n += 1
                    ok = r['alarm'] == o[f'{k}_alarm'] and (k == 'p365' or (abs(r['TP_fire'] / sd.nGT[1] - o[f'{k}_R_fire']) < 1e-12 and abs(r['TP_smoke'] / sd.nGT[0] - o[f'{k}_R_smoke']) < 1e-12))
                    bad += not ok
print('회귀 확인', n, '건, 불일치', bad)
