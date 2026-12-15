#!/usr/bin/env python3
"""C3-12 통합표 — 조건별 D 대비 이미지 오경보 변화(90% CI·판정), 박스 FP, Additional FN, Recall 변화, verifier 호출률, latency 비용을 한 표에.
입력: ../c3s67_261018/runs/analysis_62/C3_05_results_by_seed_261018s67.csv (det×state×seed×cond 원시값, 5 seed), C3_06_paired_comparison_261018s67.csv (등록 대비 P1~P8, 블록 10).
처리 시간 열 = r5(2026-10-29 교차 6반복, ../latency_r5_261029/latency_r4r5_pooled_261029.csv)의 이미지당 검증 단계 가산 평균(V-ext·C+V-ext, Base·HN3600만 측정). 10/30 갱신(이전 r1~r3 상수 폐기). 사용: python3 -I build_c3_12.py"""
import pandas as pd, numpy as np
P = '../c3s67_261018/runs/analysis_62/'
A = pd.read_csv(P + 'C3_05_results_by_seed_261018s67.csv'); B = pd.read_csv(P + 'C3_06_paired_comparison_261018s67.csv')
DET = {'waam': 'WAAM', 'v8n': 'YOLOv8n'}; ST = {'base': 'Base', 'hn3600': 'HN3600', 'g3600': 'G3600(참고)'}
COND = {'D': ('D', None), 'Vin': ('V-in', 'P3 V-in − D'), 'CVin': ('C+V-in', 'P4 C+V-in − D'), 'Vext': ('V-ext', 'P5 V-ext − D'), 'CVext': ('C+V-ext', 'P6 C+V-ext − D')}
# 처리 시간: r5(A5000 GPU 0, seed 3 최종 운용점, 300장, FP32 batch 1, 교차 순서 6반복 전수) 검증 단계 가산 평균(이미지당). V-in·G3600은 r5 측정 범위 밖 → 미측정.
L5 = pd.read_csv('../latency_r5_261029/latency_r4r5_pooled_261029.csv'); L5 = L5[L5.group.str.startswith('r5')]
def lat(det, state, cond):
    if cond == 'D': return '0', np.nan, np.nan
    if cond not in ('V-ext', 'C+V-ext') or state not in ('Base', 'HN3600'): return '미측정', np.nan, np.nan
    r = L5[(L5.name == f'{det}|{state}') & (L5.pipeline == cond)].iloc[0]
    return f'{r.add_all_mean_avg:.2f} ms ({r.add_all_mean_min:.2f}–{r.add_all_mean_max:.2f}; DEF 대비 +{r.add_pct_of_DEF_avg:.0f}%)', r.add_all_mean_avg, r.calls_per_img
m = lambda s: str(s).replace('-', '−')
def ci(state, contrast, probe):
    q = B[(B.state == state) & (B.contrast == contrast) & (B.metric == 'alarm') & (B.probe == probe)]
    if not len(q): return '—'
    r = q.iloc[0]; return m(f'{r.pct:+.1f}% [{r.lo:+.1f}, {r.hi:+.1f}] {r.verdict}')
rows = []
for state in ['base', 'hn3600', 'g3600']:
    for det in DET:
        for cond, (name, contrast) in COND.items():
            q = A[(A.state == state) & (A.det == det) & (A.cond == cond)]
            if not len(q): continue
            d = A[(A.state == state) & (A.det == det) & (A.cond == 'D')].set_index('seed'); qq = q.set_index('seed'); common = qq.index.intersection(d.index)
            far = 100 * qq.p365_far.mean(); dfar = 100 * (qq.loc[common].p365_far / d.loc[common].p365_far - 1).mean() if cond != 'D' else 0.0
            rows.append({'state': ST[state], 'detector': DET[det], 'cond': name, 'n_seed': len(q), 'p365_far_mean': far,
                         'p365_vsD': ci(state, contrast, 'p365') if contrast else '기준', 'fasdd_vsD': ci(state, contrast, 'fasdd') if contrast else '기준', 'dtest_vsD': ci(state, contrast, 'dtest') if contrast else '기준',
                         'p365_boxFP_mean': qq.p365_FP.mean(), 'dtest_addFN_fire': qq.dtest_addFN_fire.mean(), 'dtest_addFN_smoke': qq.dtest_addFN_smoke.mean(),
                         'val_dR_fire_pp': qq.val_dR_fire_pp.mean(), 'val_dR_smoke_pp': qq.val_dR_smoke_pp.mean(), 'dtest_dR_fire_pp': qq.dtest_dR_fire_pp.mean(), 'dtest_dR_smoke_pp': qq.dtest_dR_smoke_pp.mean(),
                         'call_ratio_p365': qq.p365_call_ratio.mean() if cond != 'D' else 0.0, 'call_ratio_dtest': qq.dtest_call_ratio.mean() if cond != 'D' else 0.0,
                         'latency_add_mean_r5': lat(DET[det], ST[state], name)[0], 'latency_add_mean_r5_ms': lat(DET[det], ST[state], name)[1], 'calls_per_img_r5': lat(DET[det], ST[state], name)[2]})
T = pd.DataFrame(rows); T.to_csv('C3_12_cost_table.csv', index=False, float_format='%.3f')
f1 = lambda v: m(f'{v:+.2f}'); f0 = lambda v: f'{v:.0f}'
def tbl(h, rr): return '| ' + ' | '.join(h) + ' |\n|' + '---|' * len(h) + '\n' + '\n'.join('| ' + ' | '.join(map(str, r)) + ' |' for r in rr) + '\n'
H = ['detector', '조건', 'Places365 오경보율 %', 'Places365 D 대비 [90% CI] 판정', 'FASDD D 대비', 'D-Fire Test D 대비', 'Places365 박스 FP', 'Test 추가 FN Fire / Smoke', 'Val ΔR Fire / Smoke %p', 'Test ΔR Fire / Smoke %p', 'verifier 호출률 P365 / Test', '이미지당 검증 단계 가산 평균 ms (r5, 6반복 범위)']
md = ['# C3-12 통합표 — 후단 조건별 효과·손실·비용 (2026-10-29; 처리 시간 열 2026-10-30 r5로 갱신)', '',
      '> A5000 세대, 5 seed(3~7), 블록 10(두 detector 합침)의 등록 대비(P3~P6)를 그대로 인용. 조건 = 같은 detector·seed의 DEF(c ≥ 0.25) 검출 목록에 D(문턱)·V-in(내부 FP verifier)·V-ext(외부 negative verifier)·C(+calibration)를 적용. 운용점은 D-Fire Val에서 클래스별 Recall 예산 1.0%p 안에서 선택. Places365 오경보율 = exVolc 36,400장 중 유지 검출이 1개 이상인 이미지 비율. "추가 FN"은 DEF 대비 D-Fire Test에서 추가로 놓친 GT 수(seed 평균). verifier 호출률 = 평가셋에서 verifier가 실제 호출된 검출 비율(seed 평균). 처리 시간 열은 r5 측정(2026-10-29, A5000 GPU 0 한 장, detector·verifier seed 3의 최종 운용점, 300장, FP32 batch 1, 이미지 단위 교차 순서 6반복 전수)의 이미지당 **검증 단계 가산 평균**(crop + verifier 추론 + 점수 결합을 직접 계측)이며, 전체 처리 시간의 평균 차이(V-ext − Detector-Default: WAAM Base 1.31 / YOLOv8n Base 1.09 / WAAM HN3600 1.02 / YOLOv8n HN3600 1.94 ms)와는 다른 지표다(별도 표 `reports/latency_r5_261029/tables_261029.md`). 검증 대상 검출 영역 1개당 배분한 평균 비용은 약 3 ms(여러 영역을 묶어 처리한 결과의 평균), 미호출 이미지의 가산은 약 0.01 ms. V-in·G3600 조건은 r5 측정 범위 밖(미측정). 1 GPU·seed 3·단일 날짜 조건이며 5 seed·다른 장비로 일반화하지 않는다. 입력: `reports/c3s67_261018/runs/analysis_62/C3_05·C3_06_*_261018s67.csv`.', '']
for state in ['Base', 'HN3600', 'G3600(참고)']:
    t = T[T.state == state]
    if not len(t): continue
    rr = [[q.detector, q.cond, f'{q.p365_far_mean:.2f}', q.p365_vsD, q.fasdd_vsD, q.dtest_vsD, f0(q.p365_boxFP_mean), f'{q.dtest_addFN_fire:.0f} / {q.dtest_addFN_smoke:.0f}', f'{f1(q.val_dR_fire_pp)} / {f1(q.val_dR_smoke_pp)}', f'{f1(q.dtest_dR_fire_pp)} / {f1(q.dtest_dR_smoke_pp)}', f'{q.call_ratio_p365:.2f} / {q.call_ratio_dtest:.2f}' if q.cond != 'D' else '—', q.latency_add_mean_r5] for _, q in t.iterrows()]
    note = ' — V-in만 평가. V-ext는 학습 negative가 G3600 학습 데이터와 같은 원천 풀(g10000)에서 나와 "같은 자원의 두 투입 위치" 비교 목적에 맞지 않아 등록 비교에서 제외(탐색적); 이미지 중복은 0건' if state.startswith('G3600') else ''
    md += [f'## {state}{note}', '', tbl(H, rr)]
md += ['- 주의: "D 대비 [90% CI] 판정" 세 열은 등록 대비(블록 10 = 두 detector × 5 seed 합침)라 WAAM·YOLOv8n 행에 같은 값이 들어간다. detector별 값은 §별도 블록 5 표(C3_06 by 열) 참조. 오경보율·박스 FP·추가 FN·ΔR·호출률은 detector별 seed 평균.', '- 읽기: Places365 열의 음수 = D보다 오경보가 낮음(좋음). 추가 FN·ΔR 열은 Recall 손실(음수 = 손실). 호출률이 낮을수록 verifier 비용이 작다.', '- 처리 시간 정정(10/30): 이전 버전의 열 "이미지당 추가 시간(11장)"(r1~r3 범위 +0.97~+1.39 ms, 상한 추정)은 r5 값으로 교체. r4(순차 3회)의 중앙값 차이 +0.1~+0.5 ms는 미호출 이미지가 69~80%라 0 근처로 수렴하고 반복마다 부호가 바뀌는 지표여서 비용 지표로 쓰지 않는다(철회). 반복 간 Detector-Default 속도 변동의 원인(첫 패스·batch 크기 준비·호스트 지연 등)은 추정이다.', '', '*생성: `reports/c3_table_261029/build_c3_12.py`.*']
open('C3_12_cost_table.md', 'w', encoding='utf8').write('\n'.join(md)); print(T.groupby('state').size().to_dict())
