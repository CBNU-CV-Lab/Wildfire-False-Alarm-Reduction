#!/usr/bin/env python
"""같은 탐지율(D 의 Val 운용점) 비교 — 최종 C3 규칙판 (2026-10-30, 후속 보완 분석; 최종 주 분석 C3_05/06 을 덮어쓰지 않음).
사전 등록(결과 열람 전 고정):
  - 입력: c10 캐시(DEF c ≥ 0.25)·verifier 점수 parquet(scores_in/ext)·C3_04_final_config_261018s67.json 의 u_d·T(최종값 유지). 학습·추론 없음.
  - 대상: Base·HN3600 × {WAAM, YOLOv8n} × seed 3~7 (블록 10, state 별). 조건: V-in@D, C+V-in@D, V-ext@D, C+V-ext@D (직렬 규칙·u_d·T 는 최종 C3 와 동일, 문턱 t 만 바꿈).
  - 기준: D = c ≥ t_D(C3_04). 탐지율을 맞추는 규칙: D-Fire Val 에서 Fire TP 와 Smoke TP 가 각각 D 의 값 이상이 되는 가장 큰 t (= t*_exact). 허용 오차 0 (클래스별로 D 보다 낮지 않음).
    보조: 클래스별 −0.10%p 까지 허용하는 가장 큰 t (= t*_tol; 참고 행). 두 클래스 탐지율을 동시에 '정확히 같게' 맞추는 것은 문턱 1개로 불가능하므로, 실제 Val 탐지율 차이(pp)를 그대로 공개한다.
  - 임계값 선택은 Val 에서만. Test·FASDD·Places365 는 선택 뒤 1회 계산.
  - 판정: 문서 43 §D-4 등록 규칙(블록 로그비 평균, 90% t CI, band [−13.0%, +15%]; ① CI 전체 band 안 → 동등 ② CI 가 0 배제 → 차이 ③ 미결). 주 지표 Places365 exVolc FAR_A(실제 불 119장 제외), 병기 FAR, FASDD·Test 무화재 FAR.
출력: runs/analysis_62/dv_final_261030/{dvf_runs.csv, dvf_contrasts.csv, dvf_report.txt}"""
import os, sys, json, math, time
import numpy as np, pandas as pd
sys.path.insert(0, 'scripts/verify_v2')
from c3_compare import *
SEEDS5 = (3, 4, 5, 6, 7); CONDS_V = ('Vin', 'CVin', 'Vext', 'CVext'); OUTD = f'{OUT}/dv_final_261030'; os.makedirs(OUTD, exist_ok=True)
TT = {4: 2.132, 9: 1.833, 5: 2.015, 8: 1.860, 7: 1.895, 6: 1.943, 3: 2.353, 2: 2.920, 1: 6.314}
cfg = json.load(open(f'{OUT}/C3_04_final_config_261018s67.json'))['per_run_cond']
meta = load_meta(); exc = excluded_test(run_name('waam', 'base', 3)); G = gt_all(exc)
def verdict(v):
    m = float(np.mean(v)); h = TT[len(v) - 1] * float(np.std(v, ddof=1)) / math.sqrt(len(v)); p = lambda z: 100 * (math.exp(z) - 1); lo, hi = p(m - h), p(m + h)
    ver = '동등' if (lo >= -13.0 and hi <= 15.0) else ('차이' if (lo > 0 or hi < 0) else '미결')
    return dict(pct=p(m), lo=lo, hi=hi, n=len(v), n_neg=int(sum(x < 0 for x in v)), verdict=ver)
rows = []; t_all = time.time()
for state in STATES:
    for det in DETS:
        for seed in SEEDS5:
            run_ = run_name(det, state, seed); t0 = time.time(); S = load_run(run_, G, meta, variants=('in', 'ext')); val = S['val']
            nF, nS = val.nGT[1], val.nGT[0]; rf = np.array([f in meta['realfire'] for f in S['p365'].files])
            def evaluate_all(cond, T, u, t):
                out = {}
                for key in ('val', 'dtest', 'fasdd', 'p365'):
                    sd = S[key]; g = gscore(sd, cond, T, u); keep = g >= t; r = sd.evaluate(keep)
                    out[f'{key}_kept'] = r['kept']; out[f'{key}_FP'] = r['FP']
                    if u is not None: out[f'{key}_calls'] = int(((sd.c >= C0) & (sd.c < u)).sum())
                    if key != 'p365':
                        for c in (0, 1): out[f'{key}_R_{CLSN[c]}'] = r[f'TP_{CLSN[c]}'] / sd.nGT[c]; out[f'{key}_TP_{CLSN[c]}'] = r[f'TP_{CLSN[c]}']
                    if key != 'val': out[f'{key}_alarm'] = r['alarm']; out[f'{key}_far'] = r['alarm'] / meta['N'][key]
                    if key == 'p365': out['p365_alarm_A'] = int(len(set(sd.files[keep & ~rf]))); out['p365_far_A'] = out['p365_alarm_A'] / meta['N']['p365_A']
                return out
            tD = cfg[f'{run_}|D']['t']; rD = evaluate_all('D', None, None, tD); TPF_D, TPS_D = rD['val_TP_fire'], rD['val_TP_smoke']
            rows.append(dict(run=run_, det=det, state=state, seed=seed, cond='D', variant='ref', T=None, u_d=None, t=tD, **rD))
            for cond in CONDS_V:
                c = cfg[f'{run_}|{cond}']; u, T = c['u_d'], c['T']
                if u is None: continue
                rec = val.scan(gscore(val, cond, T, u))   # t 내림차순 누적
                for variant, tolF, tolS in (('exact', 0, 0), ('tol01', math.floor(nF * 0.001), math.floor(nS * 0.001))):
                    tstar = None
                    for t, kept, tpF, tpS, fp in rec:
                        if tpF >= TPF_D - tolF and tpS >= TPS_D - tolS: tstar = t; break
                    if tstar is None: rows.append(dict(run=run_, det=det, state=state, seed=seed, cond=cond, variant=variant, T=T, u_d=u, t=None, reach=False)); continue
                    r = evaluate_all(cond, T, u, tstar)
                    rows.append(dict(run=run_, det=det, state=state, seed=seed, cond=cond, variant=variant, T=T, u_d=u, t=tstar, reach=True, **r,
                                     val_dR_fire_pp=(r['val_R_fire'] - rD['val_R_fire']) * 100, val_dR_smoke_pp=(r['val_R_smoke'] - rD['val_R_smoke']) * 100,
                                     dtest_dR_fire_pp=(r['dtest_R_fire'] - rD['dtest_R_fire']) * 100, dtest_dR_smoke_pp=(r['dtest_R_smoke'] - rD['dtest_R_smoke']) * 100,
                                     fasdd_dR_fire_pp=(r['fasdd_R_fire'] - rD['fasdd_R_fire']) * 100, fasdd_dR_smoke_pp=(r['fasdd_R_smoke'] - rD['fasdd_R_smoke']) * 100,
                                     dtest_addFN=(rD['dtest_TP_fire'] + rD['dtest_TP_smoke']) - (r['dtest_TP_fire'] + r['dtest_TP_smoke']), fasdd_addFN=(rD['fasdd_TP_fire'] + rD['fasdd_TP_smoke']) - (r['fasdd_TP_fire'] + r['fasdd_TP_smoke']),
                                     cond_t_final=c['t'], t_minus_final=tstar - c['t']))
            print(f'{run_} {time.time() - t0:.0f}s', flush=True)
D = pd.DataFrame(rows); D.to_csv(f'{OUTD}/dvf_runs.csv', index=False)
con = []; L = [f'# dv_final 2026-10-30 | 같은 탐지율(D Val 운용점) 비교, 최종 C3 규칙 | {time.strftime("%F %T")}']
for state in STATES:
    for cond in CONDS_V:
        for variant in ('exact', 'tol01'):
            for metric in ('p365_far_A', 'p365_far', 'fasdd_far', 'dtest_far', 'p365_FP'):
                for dets, scope in (((('waam', 'v8n'), 'pooled')), ((('waam',), 'waam')), ((('v8n',), 'v8n'))):
                    v = []
                    for det in dets:
                        for seed in SEEDS5:
                            a = D[(D.state == state) & (D.det == det) & (D.seed == seed) & (D.cond == cond) & (D.variant == variant)]; b = D[(D.state == state) & (D.det == det) & (D.seed == seed) & (D.cond == 'D')]
                            if len(a) and len(b) and a.reach.iloc[0] and a[metric].iloc[0] > 0 and b[metric].iloc[0] > 0: v.append(math.log(a[metric].iloc[0] / b[metric].iloc[0]))
                    if len(v) < 3: continue
                    r = verdict(v); sub = D[(D.state == state) & (D.det.isin(dets)) & (D.cond == cond) & (D.variant == variant) & (D.reach == True)]
                    con.append(dict(state=state, contrast=f'{CNAME[cond]}@D − D', variant=variant, metric=metric, scope=scope, registered=(variant == 'exact' and metric == 'p365_far_A' and scope == 'pooled'), **r,
                                    val_dR_fire_pp_mean=sub.val_dR_fire_pp.mean(), val_dR_smoke_pp_mean=sub.val_dR_smoke_pp.mean(), val_dR_fire_pp_min=sub.val_dR_fire_pp.min(), val_dR_smoke_pp_min=sub.val_dR_smoke_pp.min(),
                                    dtest_dR_fire_pp_mean=sub.dtest_dR_fire_pp.mean(), dtest_dR_smoke_pp_mean=sub.dtest_dR_smoke_pp.mean(), fasdd_dR_fire_pp_mean=sub.fasdd_dR_fire_pp.mean(), fasdd_dR_smoke_pp_mean=sub.fasdd_dR_smoke_pp.mean(), n_reach=len(sub)))
C = pd.DataFrame(con); C.to_csv(f'{OUTD}/dvf_contrasts.csv', index=False)
for r in C.itertuples():
    if r.metric in ('p365_far_A', 'fasdd_far', 'dtest_far') and r.scope == 'pooled':
        L.append(f'{r.state:7s} {r.contrast:14s} [{r.variant}] {r.metric:10s} n={r.n} {r.pct:+6.1f}% [{r.lo:+6.1f}, {r.hi:+6.1f}] 감소 {r.n_neg}/{r.n} → {r.verdict} | Val ΔR F/S 평균 {r.val_dR_fire_pp_mean:+.2f}/{r.val_dR_smoke_pp_mean:+.2f}pp (최소 {r.val_dR_fire_pp_min:+.2f}/{r.val_dR_smoke_pp_min:+.2f}) | Test ΔR {r.dtest_dR_fire_pp_mean:+.2f}/{r.dtest_dR_smoke_pp_mean:+.2f} | FASDD ΔR {r.fasdd_dR_fire_pp_mean:+.2f}/{r.fasdd_dR_smoke_pp_mean:+.2f}')
L.append(f'reach=False 행: {int((D.reach == False).sum()) if "reach" in D else 0} | {time.time() - t_all:.0f}s'); open(f'{OUTD}/dvf_report.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
