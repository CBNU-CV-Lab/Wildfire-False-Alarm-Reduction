#!/usr/bin/env python
"""교수 C1 지시서 v3 §4.5~4.7·Table C1-2A/2B — 같은 seed 인접 규모 대비(로그비 90% t 구간)와 1,000장당 한계효과 M(90% t 구간).
  입력 C1_02_run_level_metrics_a5k.csv(Places365 exVolc, 원래 FAR @ t_ref). seed 3~7 중 두 규모·Base 가 모두 있는 공통 seed만 쓴다.
  detector별(블록 = seed)로 계산하고, 참고로 detector 합친 값(블록 = det × seed, 기존 문서 43 규칙)을 붙인다. 판정 밴드 ±15%(문서 43, 지시서 ±δ 에 해당).
  새 판정이 아니라 지시서 형식의 재계산이다. 정본 판정은 문서 64·67·72·75. 10/29: 입력 far_runs_w87(456 run; DUPP2000·3600 문서 86, DUPR2000·3600 문서 89 추가), 템플릿 구간(1000→3600·3600→10000·2000→3600)과 촘촘 사다리(100·300, 3 seed) 추가."""
import math, numpy as np, pandas as pd
from scipy import stats
M_ = pd.read_csv('C1_02_run_level_metrics_a5k.csv'); P = M_[M_.eval_set == 'Places365 exVolc']
far = {(r.detector, r.train_arm, r.seed): r.far_pct for r in P.itertuples()}
LADDER = {'G': [0, 250, 500, 1000, 2000, 3600, 5000, 7000, 10000], 'S': [0, 250, 500, 1000, 2000, 3600]}
arm = lambda k, n: 'base' if n == 0 else (f'nGc{n}' if k == 'G' else f'n3c{n}')
MARG = math.log(1.15)
def ci(x):
    x = np.array(x); m = x.mean(); h = stats.t.ppf(0.95, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)); return m, m - h, m + h
PAIRS = [(k, a, b, '인접') for k, L in LADDER.items() for a, b in zip(L[:-1], L[1:])]
PAIRS += [('G', 1000, 3600, '템플릿'), ('G', 3600, 10000, '템플릿'), ('G', 2000, 3600, '템플릿'), ('G', 3600, 7000, '템플릿'), ('S', 1000, 3600, '템플릿'), ('S', 2000, 3600, '인접')]
PAIRS += [('G', 0, 100, '촘촘(3 seed)'), ('G', 100, 300, '촘촘(3 seed)'), ('G', 300, 500, '촘촘(3 seed)')]
seen = set(); PAIRS = [p for p in PAIRS if not (p[:3] in seen or seen.add(p[:3]))]
rows = []
for k, a, b, kind in PAIRS:
    if True:
        for dets, lab in ((('waam',), 'WAAM'), (('v8n',), 'YOLOv8n'), (('waam', 'v8n'), '합침(참고)')):
            d, Ms, seeds = [], [], []
            for det in dets:
                for s in (3, 4, 5, 6, 7):
                    fa, fb, f0 = far.get((det, arm(k, a), s)), far.get((det, arm(k, b), s)), far.get((det, 'base', s))
                    if None in (fa, fb, f0) or any(pd.isna(v) for v in (fa, fb, f0)): continue
                    d.append(math.log(fb / fa)); Ms.append((100 * (1 - fb / f0) - 100 * (1 - fa / f0)) * 1000 / (b - a)); seeds.append(f'{det[0]}{s}')
            if len(d) < 2: continue
            m, lo, hi = ci(d); p = lambda x: (math.exp(x) - 1) * 100
            v = '동등' if lo >= -MARG and hi <= MARG else '차이' if (lo > 0 or hi < 0) else '미결'
            mm, mlo, mhi = ci(Ms)
            rows.append(dict(arm=k, interval=f'{a if a else "Base"}→{b}', kind=kind, detector=lab, n_blocks=len(d), seeds=' '.join(seeds),
                             rel_change_pct=round(p(m), 1), ci_lo_pct=round(p(lo), 1), ci_hi_pct=round(p(hi), 1), verdict_band15=v,
                             M_pp_per_1000=round(mm, 2), M_ci_lo=round(mlo, 2), M_ci_hi=round(mhi, 2)))
D = pd.DataFrame(rows); D.to_csv('C1_03_scale_paired_and_C1_04_marginal.csv', index=False)
pd.set_option('display.width', 250); print(D.drop(columns=['seeds']).to_string(index=False))
