#!/usr/bin/env python
"""C1_09(원래 FAR vs FAR_A 판정 비교)·C1_11(t_ref vs conf 0.25 판정 비교) 재생성 — 10/26판은 즉석 코드로 만들었고(스크립트 없음) 10/28판부터 이 스크립트가 정본.
  입력: ./C1_03·05·06(원래, t_ref) / far_a/ 같은 표(FAR_A) / conf025/ 같은 표(conf 0.25). 합침(참고) 행 포함. 열 형식은 10/26판과 같다."""
import pandas as pd
def load(d):
    S = pd.read_csv(f'{d}C1_03_scale_paired_and_C1_04_marginal.csv'); C = pd.read_csv(f'{d}C1_05_composition_paired.csv'); D = pd.read_csv(f'{d}C1_06_domain_generalization.csv')
    out = []
    for r in S.itertuples(): out.append(dict(table='03', contrast=r.arm, interval=r.interval, detector=r.detector, eval_set='', unit='', s=f'{r.rel_change_pct:+.1f} [{r.ci_lo_pct:+.1f}, {r.ci_hi_pct:+.1f}] {r.verdict_band15}', v=r.verdict_band15, pct=r.rel_change_pct))
    for r in C.itertuples(): out.append(dict(table='05', contrast=r.contrast, interval='', detector=r.detector, eval_set='', unit='', s=f'{r.pct:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}] {r.verdict}', v=r.verdict, pct=r.pct))
    for r in D.itertuples(): out.append(dict(table='06', contrast=r.contrast, interval='', detector=r.detector, eval_set=r.eval_set, unit=r.unit, s=f'{r.pct:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}] {r.verdict}', v=r.verdict, pct=r.pct))
    return pd.DataFrame(out)
K = ['table', 'contrast', 'interval', 'detector', 'eval_set', 'unit']
A, B, Cc = load(''), load('far_a/'), load('conf025/')
m = A.merge(B, on=K, suffixes=('', '_A'))
m['원래'] = m.s; m['FAR_A'] = m.s_A; m['강건'] = ['예' if a == b else '아니오' for a, b in zip(m.v, m.v_A)]; m['약한 쪽'] = [a if a == b else '미결' for a, b in zip(m.v, m.v_A)]
m[K[:4] + ['원래', 'FAR_A', '강건', '약한 쪽', 'eval_set', 'unit']].to_csv('C1_09_FAR_A_sensitivity.csv', index=False)
print(f'C1_09: 대비 {len(m)} | 판정 불일치 {(m.강건 == "아니오").sum()}: ' + '; '.join(f'{r.table} {r.contrast} {r.interval} {r.detector} {r.eval_set}: {r.v}→{r.v_A}' for r in m[m.강건 == '아니오'].itertuples()))
n = A.merge(Cc, on=K, suffixes=('', '_c'))
n['t_ref(고정 Recall)'] = n.s; n['conf 0.25 고정'] = n.s_c; n['판정 일치'] = ['예' if a == b else '아니오' for a, b in zip(n.v, n.v_c)]; n['방향 일치'] = ['예' if (a >= 0) == (b >= 0) else '아니오' for a, b in zip(n.pct, n.pct_c)]
n['table'] = n.table.map({'03': 'C1-2A', '05': 'C1-3', '06': 'C1-4'}); n['contrast'] = [f'{c} {i}'.strip() for c, i in zip(n.contrast, n.interval)]
n[['table', 'contrast', 'detector', 't_ref(고정 Recall)', 'conf 0.25 고정', '판정 일치', '방향 일치', 'eval_set', 'unit']].to_csv('C1_11_tref_vs_conf025_sensitivity.csv', index=False)
print(f'C1_11: 대비 {len(n)} | 판정 불일치 {(n["판정 일치"] == "아니오").sum()} | 방향 불일치 {(n["방향 일치"] == "아니오").sum()}')
print('C1_11 DUPP·DUPR 행:'); print(n[n.contrast.str.contains('DUPP|DUPR')][['contrast', 'detector', 't_ref(고정 Recall)', 'conf 0.25 고정', '판정 일치']].to_string(index=False))
