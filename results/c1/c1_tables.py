#!/usr/bin/env python
"""교수 C1 지시서 v3 Table C1-1B · C1-3 · C1-4 (A5000 세대, 고정 recall t_ref 이미지 오경보율). 입력 C1_02_run_level_metrics_a5k.csv. 판정 규칙 = 문서 43 §D-4(로그비 90% t, 밴드 ±15%) 재계산 — 정본 판정은 각 번호 문서.
  모든 대비는 detector별(블록 = 공통 seed)과 합침(참고, 블록 = det × seed)을 함께 낸다. 3080 세대 C1-1A 는 10/17 tableA_3080_boxFP.csv 를 그대로 쓴다(합치지 않음)."""
import math, numpy as np, pandas as pd
from scipy import stats
M = pd.read_csv('C1_02_run_level_metrics_a5k.csv'); MARG = math.log(1.15)
# 10/29: 입력 far_runs_w87(456 run). 10/28판 + DUPR2000·3600(구성 유지 복제, 문서 87·89) 행. 10/28: 입력 far_runs_w84(436 run). 10/26판 + DUPP2000·3600(화재 포함 복제, 문서 84·86) 행. 'step' 은 batch iteration(미니배치 반복 횟수) 의 뜻 — 문서 85 §1. 3080 C1-1A 는 c1_3080.py.
EVS = {'Places365 exVolc': 'P365', 'FASDD-UAV val(무화재)': 'FASDD', 'D-Fire Test(무화재)': 'Test', 'SkyFinder600v2': 'Sky'}
key = {(r.detector, r.train_arm, r.seed, EVS.get(r.eval_set)): r for r in M.itertuples() if r.eval_set in EVS}
DET = {'waam': 'WAAM', 'v8n': 'YOLOv8n'}; SEEDS = (3, 4, 5, 6, 7)
def ci(x):
    x = np.array(x); m = x.mean(); h = stats.t.ppf(0.95, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)); return m, m - h, m + h
def lf(a, n): return math.log((a + 0.5) / (n + 1)) if a == 0 else math.log(a / n)
def con(a, b, ev='P365', dets=('waam', 'v8n'), col='fa_image_count'):
    d = []
    for det in dets:
        for s in SEEDS:
            ra, rb = key.get((det, a, s, ev)), key.get((det, b, s, ev))
            if ra is None or rb is None: continue
            if col == 'sky_camera_far':
                va, vb = ra.sky_camera_far, rb.sky_camera_far
                if pd.isna(va) or pd.isna(vb) or va <= 0 or vb <= 0: continue
                d.append(math.log(va / vb))
            else: d.append(lf(ra.fa_image_count, ra.eval_n_nonfire) - lf(rb.fa_image_count, rb.eval_n_nonfire))
    if len(d) < 2: return None
    m, lo, hi = ci(d); p = lambda x: (math.exp(x) - 1) * 100
    v = '동등' if lo >= -MARG and hi <= MARG else '차이' if (lo > 0 or hi < 0) else '미결'
    return dict(n=len(d), pct=round(p(m), 1), lo=round(p(lo), 1), hi=round(p(hi), 1), verdict=v, n_dec=int((np.array(d) < 0).sum()))
# ---- C1-1B
rows = []
for det in ('waam', 'v8n'):
    for k, L in (('G', [100, 250, 300, 500, 1000, 2000, 3600, 5000, 7000, 10000]), ('S', [250, 500, 1000, 2000, 3600])):
        for n in [0] + L:
            a = 'base' if n == 0 else (f'nGc{n}' if k == 'G' else f'n3c{n}')
            if n == 0 and k == 'S': continue
            far, red, dvf, dvs, dtf, dts, ss = [], [], [], [], [], [], []
            for s in SEEDS:
                r, b = key.get((det, a, s, 'P365')), key.get((det, 'base', s, 'P365'))
                t, tb = key.get((det, a, s, 'Test')), key.get((det, 'base', s, 'Test'))
                if r is None or b is None: continue
                ss.append(s); far.append(r.far_pct); red.append(100 * (1 - r.far_pct / b.far_pct))
                dvf.append(100 * (r.val_recall_fire - b.val_recall_fire)); dvs.append(100 * (r.val_recall_smoke - b.val_recall_smoke))
                if t is not None and tb is not None: dtf.append(100 * (t.recall_fire - tb.recall_fire)); dts.append(100 * (t.recall_smoke - tb.recall_smoke))
            f = lambda x: f'{np.mean(x):+.2f}' if x else ''
            rows.append(dict(detector=DET[det], arm='Base' if n == 0 else k, n_added=n, seeds=' '.join(map(str, ss)), FAR_mean=round(np.mean(far), 2), FAR_sd=round(np.std(far, ddof=1), 2),
                             reduction_pct_mean=round(np.mean(red), 1), reduction_pct_sd=round(np.std(red, ddof=1), 1), dR_val_fire_pp=f(dvf), dR_val_smoke_pp=f(dvs),
                             dR_test_fire_pp=f(dtf), dR_test_smoke_pp=f(dts), min_dR_test_smoke_pp=round(min(dts), 2) if dts else None))
pd.DataFrame(rows).to_csv('C1_1B_a5k_scale_table.csv', index=False)
# ---- C1-3 구성 대비
COMP = [('O1000 − G1000', 'nOc1000', 'nGc1000', '1,000/1,000', '출처(OpenImages vs COCO)·장면 분포'),
        ('NH1000 − G1000', 'nNH1000', 'nGc1000', '1,000/1,000', '선별(하늘·구름)·장면 분포'),
        ('CF1000 − G1000', 'nCF1000', 'nGc1000', '1,000/1,000', '장면 구성(같은 COCO 출처의 혼동 장면)'),
        ('S1000 − G1000', 'n3c1000', 'nGc1000', '1,000/1,000', '출처(Commons vs COCO)·장면 구성·선별'),
        ('S3600 − G3600', 'n3c3600', 'nGc3600', '3,600/3,600', '출처·장면 구성·선별'),
        ('G3600+S3600 − G3600', 'n3cG3600', 'nGc3600', '7,200/3,600', '장수·batch iteration(+20%)·출처 혼합'),
        ('G1000 − DUP1000', 'nGc1000', 'ndup1000', '1,000/1,000(DUP=기존 무화재 복제)', '새 장면 vs 기존 이미지 재노출(같은 batch iteration)'),
        ('G3600 − DUP3600', 'nGc3600', 'ndup3600', '3,600/3,600', '새 장면 vs 기존 이미지 재노출(같은 batch iteration)'),
        ('S3600 − DUP3600', 'n3c3600', 'ndup3600', '3,600/3,600', '새 장면 vs 기존 이미지 재노출(같은 batch iteration)'),
        ('DUP1000 − Base', 'ndup1000', 'base', '+1,000 항목 / 0', 'batch iteration +7%·무화재 비중 증가(같은 이미지 재노출)'),
        ('DUP3600 − Base', 'ndup3600', 'base', '+3,600 항목 / 0', 'batch iteration +26%·무화재 비중 증가(같은 이미지 재노출)'),
        ('HARD − RAND (G 풀, 점수)', 'nGH1000', 'nGc1000', '1,000/1,000', 'hardness(detector 점수), seed별 다른 목록'),
        ('CL-HARD − CL-RAND', 'nCLH1000', 'nCLR1000', '1,000/1,000', 'hardness(다양성 통제)'),
        ('CL-RAND − RAND', 'nCLR1000', 'nGc1000', '1,000/1,000', '다양성 강제'),
        ('HARD − RAND (S 풀, 장면 유사도)', 'n3H1000', 'n3c1000', '1,000/1,000', 'hardness(장면 유사도), 3 seed'),
        ('EASY − RAND (S 풀)', 'n3E1000', 'n3c1000', '1,000/1,000', 'easiness, 3 seed'),
        ('100×10 − G1000', 'nGr100x10', 'nGc1000', '100 고유 ×10 / 1,000', '고유 수(같은 항목·batch iteration)'),
        ('10×100 − 100×10', 'nGr10x100', 'nGr100x10', '10×100 / 100×10', '고유 수'),
        ('30×33 − 100×10', 'nGr30x33', 'nGr100x10', '30×33 / 100×10', '고유 수'),
        ('30×33 − G1000', 'nGr30x33', 'nGc1000', '30×33 / 1,000', '고유 수'),
        ('O100×10 − O1000', 'nOr100x10', 'nOc1000', '100×10 / 1,000 (O 풀)', '고유 수(다른 출처)'),
        ('HS − RAND (S 풀)', 'n3HS1000', 'n3c1000', '1,000/1,000', 'hard+장면 쿼터, 3 seed'),
        ('S3600+G3600 − S3600', 'n3cG3600', 'n3c3600', '7,200/3,600', '장수·batch iteration(+20%)·출처 혼합'),
        ('G3600 − S3600+G3600', 'nGc3600', 'n3cG3600', '3,600/7,200', '장수·batch iteration·출처 혼합(방향 반대 표기)')]
# batch iteration 맞춘 복제 대조 DUP_n (문서 77~83): 같은 장수·같은 batch iteration, 새 장면 vs 기존 무화재 재노출
for n in (250, 500, 1000, 2000, 3600, 5000):
    COMP += [(f'G{n} − DUP{n}', f'nGc{n}', f'ndup{n}', f'{n:,}/{n:,}', '새 장면(COCO) vs 기존 무화재 복제(같은 batch iteration)')]
    if n != 5000: COMP += [(f'S{n} − DUP{n}', f'n3c{n}', f'ndup{n}', f'{n:,}/{n:,}', '새 장면(Commons 혼동) vs 기존 무화재 복제(같은 batch iteration)')]
    COMP += [(f'DUP{n} − Base', f'ndup{n}', 'base', f'+{n:,} 항목 / 0', f'batch iteration +{n/13776*100:.0f}%·무화재 비중 증가(같은 이미지 재노출)')]
# 화재 포함 복제 대조 DUPP_n (문서 84·86): 같은 장수·같은 batch iteration, 무화재 비중은 줄고 양성 박스는 늘어남. H1~H4 = 등록 판정(문서 86), H5·H6 = 참고 표기(보고물 자동 인용 제외), H7·H8 = 참고(정본 문서 86 §3)
for n in (2000, 3600):
    COMP += [(f'G{n} − DUPP{n}', f'nGc{n}', f'ndupp{n}', f'{n:,}/{n:,}', '새 장면(COCO) vs 기존 화재 포함 복제(같은 batch iteration; 문서 86 H1·H3)'),
             (f'S{n} − DUPP{n}', f'n3c{n}', f'ndupp{n}', f'{n:,}/{n:,}', '새 장면(Commons 혼동) vs 기존 화재 포함 복제(같은 batch iteration; 문서 86 H2·H4)'),
             (f'DUPP{n} − Base', f'ndupp{n}', 'base', f'+{n:,} 항목 / 0', f'batch iteration +{n/13776*100:.0f}%·양성 비중 증가(같은 이미지 재노출; 참고, 문서 86 H7·H8)'),
             (f'DUPP{n} − DUP{n} (참고)', f'ndupp{n}', f'ndup{n}', f'{n:,}/{n:,}', '복제 대상(화재 포함 vs 무화재), 같은 batch iteration; 참고, 문서 86 H5·H6')]
# 구성 유지 복제 대조 DUPR_n (문서 87·89): 같은 장수·같은 batch iteration, 무화재 비중 45.2% = Base 유지(양성 박스는 비율대로 증가). I1~I4 = 등록 판정(문서 89), I5~I8 = 참고 표기(보고물 자동 인용 제외), I9·I10 = 참고(정본 문서 89 §3)
for n in (2000, 3600):
    COMP += [(f'G{n} − DUPR{n}', f'nGc{n}', f'ndupr{n}', f'{n:,}/{n:,}', '새 장면(COCO) vs 기존 구성 유지 복제(같은 batch iteration; 문서 89 I1·I3)'),
             (f'S{n} − DUPR{n}', f'n3c{n}', f'ndupr{n}', f'{n:,}/{n:,}', '새 장면(Commons 혼동) vs 기존 구성 유지 복제(같은 batch iteration; 문서 89 I2·I4)'),
             (f'DUPR{n} − Base', f'ndupr{n}', 'base', f'+{n:,} 항목 / 0', f'batch iteration +{n/13776*100:.0f}%·표본 구성 유지(같은 이미지 재노출; 참고, 문서 89 I9·I10)'),
             (f'DUPR{n} − DUP{n} (참고)', f'ndupr{n}', f'ndup{n}', f'{n:,}/{n:,}', '복제 대상(구성 유지 vs 무화재), 같은 batch iteration; 참고, 문서 89 I5·I6'),
             (f'DUPR{n} − DUPP{n} (참고)', f'ndupr{n}', f'ndupp{n}', f'{n:,}/{n:,}', '복제 대상(구성 유지 vs 화재 포함), 같은 batch iteration; 참고, 문서 89 I7·I8')]
COMP = [c for i, c in enumerate(COMP) if c[0] not in [x[0] for x in COMP[:i]]]
rows = []
for name, a, b, nexp, conf in COMP:
    for dets, lab in ((('waam',), 'WAAM'), (('v8n',), 'YOLOv8n'), (('waam', 'v8n'), '합침(참고)')):
        c = con(a, b, dets=dets)
        if c: rows.append(dict(contrast=name, detector=lab, N_exposure=nexp, confounders=conf, **c))
# 2×2 요인(로그 척도, 같은 seed): RAND=nGc1000, CL-RAND=nCLR1000, HARD=nGH1000, CL-HARD=nCLH1000
for dets, lab in ((('waam',), 'WAAM'), (('v8n',), 'YOLOv8n'), (('waam', 'v8n'), '합침(참고)')):
    H, Dv, I = [], [], []
    for det in dets:
        for s in SEEDS:
            g = {c: key.get((det, c, s, 'P365')) for c in ('nGc1000', 'nCLR1000', 'nGH1000', 'nCLH1000')}
            if any(v is None for v in g.values()): continue
            L = {c: lf(v.fa_image_count, v.eval_n_nonfire) for c, v in g.items()}
            H.append(0.5 * ((L['nGH1000'] - L['nGc1000']) + (L['nCLH1000'] - L['nCLR1000']))); Dv.append(0.5 * ((L['nCLR1000'] - L['nGc1000']) + (L['nCLH1000'] - L['nGH1000'])))
            I.append((L['nCLH1000'] - L['nCLR1000']) - (L['nGH1000'] - L['nGc1000']))
    for nm, x in (('2×2 hardness 주효과', H), ('2×2 diversity 주효과', Dv), ('2×2 교호작용(비율의 비)', I)):
        if len(x) >= 2:
            m, lo, hi = ci(x); p = lambda v: (math.exp(v) - 1) * 100
            v = '동등' if lo >= -MARG and hi <= MARG else '차이' if (lo > 0 or hi < 0) else '미결'
            rows.append(dict(contrast=nm, detector=lab, N_exposure='4셀 × 같은 seed', confounders='RAND 셀 = 기존 G1000 재사용', n=len(x), pct=round(p(m), 1), lo=round(p(lo), 1), hi=round(p(hi), 1), verdict=v, n_dec=int((np.array(x) < 0).sum())))
pd.DataFrame(rows).to_csv('C1_05_composition_paired.csv', index=False)
# ---- C1-4 도메인
rows = []
for name, a, b in (('O1000 − G1000', 'nOc1000', 'nGc1000'), ('S1000 − G1000', 'n3c1000', 'nGc1000'), ('S3600 − G3600', 'n3c3600', 'nGc3600'), ('G1000 − Base', 'nGc1000', 'base'), ('G3600 − Base', 'nGc3600', 'base')):
    for dets, lab in ((('waam',), 'WAAM'), (('v8n',), 'YOLOv8n'), (('waam', 'v8n'), '합침(참고)')):
        for ev in ('P365', 'FASDD', 'Test', 'Sky'):
            c = con(a, b, ev=ev, dets=dets)
            if c: rows.append(dict(contrast=name, detector=lab, eval_set=ev, unit='이미지', **c))
        c = con(a, b, ev='Sky', dets=dets, col='sky_camera_far')
        if c: rows.append(dict(contrast=name, detector=lab, eval_set='Sky', unit='카메라 평균 FAR(카메라 단위)', **c))
pd.DataFrame(rows).to_csv('C1_06_domain_generalization.csv', index=False)
print('ok')
