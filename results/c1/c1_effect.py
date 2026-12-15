#!/usr/bin/env python
"""걱정 5 — 핵심 대비의 효과 크기와 90%·95% 구간, 가족별 Holm 보정 p 를 한 표에. 입력 C1_02(t_ref, 원래 FAR). 새 판정 아님(판정 규칙은 문서 43 그대로, 90% 밴드 ±15%).
  효과 크기 = 로그비 평균의 역변환(%), 절대 FAR 차(%p, seed 평균), 같은 방향 블록 수. p = 로그비의 양측 paired t(블록 = seed). Holm 은 가족(규모·선별·반복·출처장면·도메인) 안에서 pooled p 에 적용."""
import math, numpy as np, pandas as pd
from scipy import stats
M = pd.read_csv('C1_02_run_level_metrics_a5k.csv'); EVS = {'Places365 exVolc': 'P365', 'SkyFinder600v2': 'Sky', 'FASDD-UAV val(무화재)': 'FASDD', 'D-Fire Test(무화재)': 'Test'}
key = {(r.detector, r.train_arm, r.seed, EVS[r.eval_set]): r for r in M.itertuples() if r.eval_set in EVS}
MARG = math.log(1.15)
def lf(a, n): return math.log((a + 0.5) / (n + 1)) if a == 0 else math.log(a / n)
FAM = [('규모·복제 대조', [(f'G{n} − DUP{n}', f'nGc{n}', f'ndup{n}', 'P365') for n in (250, 500, 1000, 2000, 3600, 5000)] + [(f'S{n} − DUP{n}', f'n3c{n}', f'ndup{n}', 'P365') for n in (250, 500, 1000, 2000, 3600)] + [('G3600 − G10000 (포화)', 'nGc3600', 'nGc10000', 'P365')]),
       ('선별', [('HARD − RAND (G 풀, 점수)', 'nGH1000', 'nGc1000', 'P365'), ('CL-HARD − CL-RAND', 'nCLH1000', 'nCLR1000', 'P365'), ('CL-RAND − RAND', 'nCLR1000', 'nGc1000', 'P365'), ('HARD − RAND (S 풀, 장면 유사도)', 'n3H1000', 'n3c1000', 'P365'), ('EASY − RAND (S 풀)', 'n3E1000', 'n3c1000', 'P365')]),
       ('고유 수·반복', [('100×10 − G1000', 'nGr100x10', 'nGc1000', 'P365'), ('30×33 − 100×10', 'nGr30x33', 'nGr100x10', 'P365'), ('10×100 − 100×10', 'nGr10x100', 'nGr100x10', 'P365'), ('30×33 − G1000', 'nGr30x33', 'nGc1000', 'P365'), ('O100×10 − O1000', 'nOr100x10', 'nOc1000', 'P365')]),
       ('출처·장면 구성', [('O1000 − G1000', 'nOc1000', 'nGc1000', 'P365'), ('S1000 − G1000', 'n3c1000', 'nGc1000', 'P365'), ('S3600 − G3600', 'n3c3600', 'nGc3600', 'P365'), ('CF1000 − G1000', 'nCF1000', 'nGc1000', 'P365'), ('NH1000 − G1000', 'nNH1000', 'nGc1000', 'P365')]),
       ('도메인 반전', [('O1000 − G1000 @SkyFinder', 'nOc1000', 'nGc1000', 'Sky'), ('O1000 − G1000 @FASDD', 'nOc1000', 'nGc1000', 'FASDD'), ('O1000 − G1000 @D-Fire Test', 'nOc1000', 'nGc1000', 'Test'), ('S1000 − G1000 @SkyFinder', 'n3c1000', 'nGc1000', 'Sky')])]
rows = []
for fam, L in FAM:
    for name, a, b, ev in L:
        for dets, lab in ((('waam', 'v8n'), 'pooled'), (('waam',), 'WAAM'), (('v8n',), 'YOLOv8n')):
            d, dp, fa, fb = [], [], [], []
            for det in dets:
                for s in (3, 4, 5, 6, 7):
                    ra, rb = key.get((det, a, s, ev)), key.get((det, b, s, ev))
                    if ra is None or rb is None: continue
                    d.append(lf(ra.fa_image_count, ra.eval_n_nonfire) - lf(rb.fa_image_count, rb.eval_n_nonfire)); dp.append(ra.far_pct - rb.far_pct); fa.append(ra.far_pct); fb.append(rb.far_pct)
            if len(d) < 2: continue
            x = np.array(d); n = len(x); m = x.mean(); se = x.std(ddof=1) / math.sqrt(n)
            h90, h95 = stats.t.ppf(0.95, n - 1) * se, stats.t.ppf(0.975, n - 1) * se; p = 2 * stats.t.sf(abs(m / se), n - 1) if se > 0 else 0.0
            P = lambda v: (math.exp(v) - 1) * 100
            v90 = '동등' if m - h90 >= -MARG and m + h90 <= MARG else '차이' if (m - h90 > 0 or m + h90 < 0) else '미결'
            rows.append(dict(family=fam, contrast=name, eval_set=ev, block=lab, n=n, FAR_a_mean=round(np.mean(fa), 2), FAR_b_mean=round(np.mean(fb), 2), abs_diff_pp=round(np.mean(dp), 2),
                             pct=round(P(m), 1), ci90_lo=round(P(m - h90), 1), ci90_hi=round(P(m + h90), 1), verdict90_band15=v90, ci95_lo=round(P(m - h95), 1), ci95_hi=round(P(m + h95), 1),
                             excl0_95='예' if (m - h95 > 0 or m + h95 < 0) else '아니오', n_same_dir=int((np.sign(x) == np.sign(m)).sum()), d_cohen=round(m / x.std(ddof=1), 2) if x.std(ddof=1) > 0 else None, p_two_sided=p))
R = pd.DataFrame(rows)
# Holm (가족 안, pooled 블록)
R['p_holm'] = np.nan
for fam, g in R[R.block == 'pooled'].groupby('family'):
    ps = g.p_two_sided.values; k = len(ps); order = np.argsort(ps); adj = np.empty(k)
    run = 0
    for rank, i in enumerate(order): run = max(run, (k - rank) * ps[i]); adj[i] = min(1.0, run)
    R.loc[g.index, 'p_holm'] = adj
R['p_two_sided'] = R.p_two_sided.map(lambda v: f'{v:.4f}'); R['p_holm'] = R.p_holm.map(lambda v: '' if pd.isna(v) else f'{v:.4f}')
R['excl0_95_holm'] = ['예' if (ph != '' and float(ph) < 0.05) else ('' if ph == '' else '아니오') for ph in R.p_holm]
R.to_csv('C1_10_effect_sizes_95ci_holm.csv', index=False)
pd.set_option('display.width', 280); pd.set_option('display.max_rows', 200)
print(R[R.block == 'pooled'][['family', 'contrast', 'eval_set', 'n', 'abs_diff_pp', 'pct', 'ci90_lo', 'ci90_hi', 'verdict90_band15', 'ci95_lo', 'ci95_hi', 'excl0_95', 'n_same_dir', 'd_cohen', 'p_holm', 'excl0_95_holm']].to_string(index=False))
