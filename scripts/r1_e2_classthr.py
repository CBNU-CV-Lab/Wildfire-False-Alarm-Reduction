#!/usr/bin/env python
"""Fire R1 E2(문서 93 §2, 교수 v3.5 E2): 클래스별 임계값(τ_fire, τ_smoke) 운용점. 새 학습·새 추론 없음.
대상: Base·HN3600 × WAAM·YOLOv8n × seed 3~7, 방법 D(점수 = c)와 V-ext(점수 g = inf(c ≥ u) 또는 c·v; u는 C3_04_final_config_261018s67.json 그대로).
후보 상자 = DEF(c ≥ 0.25). GT 매칭·Recall은 c3_compare.py(SetData, IoU ≥ 0.5, 클래스 일치)를 import해 그대로 쓴다.
후보 임계값 = 그 클래스 Val 상자의 실제 점수 경계(고유값) — 기존 C3 탐색(scan)과 같은 방식. 클래스 매칭은 클래스별로 독립이라 Recall은 클래스마다 따로 계산된다.
제약: 각 클래스 Val TP ≥ ceil(nGT·(R0 − δ)), δ ∈ {0.005, 0.01, 0.02}(= 0.5/1.0/2.0%p; 기존 C3의 need 계산과 같은 식).
목적: D-Fire Val 비화재 이미지(라벨 없음) 경보율 최소, 경보 = 두 클래스 합집합.
동률: 두 클래스 Recall 손실 합 최소 → 낮은 τ_fire → 낮은 τ_smoke. 실행 가능 조합이 없으면 infeasible로 기록(완화 없음).
평가: 고른 (τ_fire, τ_smoke)를 D-Fire Test·FASDD-UAV Val(리맵)·Places365-exVolc에 고정 적용. 기존 1.0%p 공통 임계값 결과(C3_05)는 다시 계산하지 않고 같은 표에 '기존'으로 붙인다.
사용: python scripts/r1_e2_classthr.py → runs/analysis_r1/e2/"""
import json, math, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, 'scripts/verify_v2'); import c3_compare as C3
OUT = 'runs/analysis_r1/e2'; os.makedirs(OUT, exist_ok=True)
CFG = json.load(open('runs/analysis_62/C3_04_final_config_261018s67.json'))['per_run_cond']
C305 = pd.read_csv('runs/analysis_62/C3_05_results_by_seed_261018s67.csv')
DELTAS = (0.005, 0.01, 0.02); STATES = (('Base', ''), ('HN3600', 'n3c3600'))
meta = C3.load_meta(); exc = C3.excluded_test('waam_dfireF1_s3_a5k'); G = C3.gt_all(exc)
val_neg = {f for f, b in G['val'].items() if not b}; NVN = len(val_neg); print('Val 비화재 이미지', NVN, flush=True)
def score(sd, meth, u):
    return sd.c.copy() if meth == 'D' else np.where(sd.c >= u, np.inf, sd.c * sd.v_ext)
def tp_curve(sd, g, c):
    """클래스 c 상자만 g로 거르고(다른 클래스는 전부 제외) 임계값별 TP_c. 반환: [(t, TP_c)] t 내림차순"""
    gc = np.where(sd.cls == c, g, -np.inf); rec = sd.scan(gc); col = 2 if c == 1 else 3
    return [(t, r[col]) for t, *r in [(x[0], x[1], x[2], x[3], x[4]) for x in rec] if t > -np.inf] if False else [(x[0], x[col]) for x in rec if x[0] > -np.inf]
def neg_max(sd, g, c, neg):
    m = (sd.cls == c) & np.isin(sd.files, list(neg)); d = pd.DataFrame(dict(f=sd.files[m], g=g[m]))
    return d.groupby('f').g.max().to_dict()
rows_op, rows_ev = [], []
t_all = time.time()
for st, tag in STATES:
    for det in ('waam', 'v8n'):
        for s in range(3, 8):
            run = f'{det}_dfireF1{tag}_s{s}_a5k'; t0 = time.time(); S = C3.load_run(run, G, meta, variants=('ext',)); val = S['val']
            d0 = {k: S[k].evaluate(np.ones(S[k].n, dtype=bool)) for k in S}
            nF, nS = val.nGT[1], val.nGT[0]; r0 = {1: d0['val']['TP_fire'] / nF, 0: d0['val']['TP_smoke'] / nS}; nG = {1: nF, 0: nS}
            for meth in ('D', 'V-ext'):
                u = None if meth == 'D' else CFG[f'{run}|Vext']['u_d']; g = score(val, meth, u)
                curve = {c: tp_curve(val, g, c) for c in (1, 0)}
                nm = {c: neg_max(val, g, c, val_neg) for c in (1, 0)}
                for dl in DELTAS:
                    need = {c: math.ceil(nG[c] * (r0[c] - dl) - 1e-9) for c in (1, 0)}
                    feas = {c: [(t, tp) for t, tp in curve[c] if tp >= need[c]] for c in (1, 0)}
                    if not feas[1] or not feas[0]:
                        rows_op.append(dict(run=run, state=st, detector=det, seed=s, method=meth, delta_pp=dl * 100, u=u, feasible=False, note='no threshold meets recall budget')); continue
                    # 경보(Val 비화재): 이미지 i 경보 ⇔ maxF_i ≥ τf 또는 maxS_i ≥ τs
                    imgs = sorted(set(nm[1]) | set(nm[0])); mF = np.array([nm[1].get(f, -np.inf) for f in imgs]); mS = np.array([nm[0].get(f, -np.inf) for f in imgs])
                    alarms = lambda tf, ts: int(((mF >= tf) | (mS >= ts)).sum())
                    tf_list = sorted({t for t, _ in feas[1]}); ts_list = sorted({t for t, _ in feas[0]})
                    tpF = dict(feas[1]); tpS = dict(feas[0]); best = None
                    amin = alarms(tf_list[-1], ts_list[-1])
                    for tf in reversed(tf_list):
                        if alarms(tf, ts_list[-1]) > amin: break
                        for ts in reversed(ts_list):
                            a = alarms(tf, ts)
                            if a > amin: break
                            key = (a, (r0[1] - tpF[tf] / nF) + (r0[0] - tpS[ts] / nS), tf, ts)
                            if best is None or key < best: best = key
                    a, dr, tf, ts = best
                    rows_op.append(dict(run=run, state=st, detector=det, seed=s, method=meth, delta_pp=dl * 100, u=u, feasible=True, tau_fire=tf, tau_smoke=ts,
                                        val_alarm=a, val_far=a / NVN, val_R_fire=tpF[tf] / nF, val_R_smoke=tpS[ts] / nS,
                                        val_dR_fire_pp=(tpF[tf] / nF - r0[1]) * 100, val_dR_smoke_pp=(tpS[ts] / nS - r0[0]) * 100, need_fire=need[1], need_smoke=need[0]))
                    for key in ('dtest', 'fasdd', 'p365'):
                        sd = S[key]; gg = score(sd, meth, u); keep = ((sd.cls == 1) & (gg >= tf)) | ((sd.cls == 0) & (gg >= ts)); r = sd.evaluate(keep)
                        ev = dict(run=run, state=st, detector=det, seed=s, method=meth, delta_pp=dl * 100, dataset=key, denom=meta['N'][key], alarm=r['alarm'], far=r['alarm'] / meta['N'][key])
                        if key != 'p365':
                            for c in (1, 0):
                                n = C3.CLSN[c]; ev[f'R_{n}'] = r[f'TP_{n}'] / sd.nGT[c]; ev[f'dR_{n}_pp'] = (r[f'TP_{n}'] - d0[key][f'TP_{n}']) / sd.nGT[c] * 100; ev[f'addFN_{n}'] = d0[key][f'TP_{n}'] - r[f'TP_{n}']
                        rows_ev.append(ev)
            print(f'{run} {time.time() - t0:.0f}s', flush=True)
OP = pd.DataFrame(rows_op); EV = pd.DataFrame(rows_ev); OP.to_csv(f'{OUT}/E2_operating_points.csv', index=False); EV.to_csv(f'{OUT}/E2_eval.csv', index=False)
print('infeasible', int((~OP.feasible).sum()), '| 총', time.time() - t_all, 's')
