#!/usr/bin/env python
"""E2 요약: δ·상태·탐지기·방법별 seed 평균(블록 5)과 같은 seed V-ext − D 차이(%p, 상대 %). 기존 1.0%p 공통 임계값(C3_05)을 '기존' 행으로 붙인다."""
import numpy as np, pandas as pd
O = 'runs/analysis_r1/e2'; EV = pd.read_csv(f'{O}/E2_eval.csv'); OP = pd.read_csv(f'{O}/E2_operating_points.csv')
C = pd.read_csv('runs/analysis_62/C3_05_results_by_seed_261018s67.csv'); C = C[C.cond.isin(['D', 'Vext'])].copy()
C['state'] = np.where(C.state == 'base', 'Base', 'HN3600'); C['method'] = C.cond.map({'D': 'D', 'Vext': 'V-ext'}); C['detector'] = C.det
old = []
for k in ('dtest', 'fasdd', 'p365'):
    x = C[['run', 'state', 'detector', 'seed', 'method']].copy(); x['delta_pp'] = 'old1.0'; x['dataset'] = k; x['far'] = C[f'{k}_far'].values
    for n in ('fire', 'smoke'):
        if k != 'p365': x[f'R_{n}'] = C[f'{k}_R_{n}'].values; x[f'dR_{n}_pp'] = C[f'{k}_dR_{n}_pp'].values; x[f'addFN_{n}'] = C[f'{k}_addFN_{n}'].values
    old.append(x)
E = pd.concat([EV.assign(delta_pp=EV.delta_pp.map(lambda d: f'new{d:.1f}'))] + old, ignore_index=True)
E = E[E.seed.between(3, 7)]
W = E.pivot_table(index=['state', 'detector', 'seed', 'delta_pp', 'dataset'], columns='method', values=['far', 'dR_fire_pp', 'dR_smoke_pp', 'addFN_smoke', 'addFN_fire']).reset_index()
W.columns = ['_'.join([c for c in col if c]) for col in W.columns]
W['far_diff_pp'] = (W['far_V-ext'] - W['far_D']) * 100; W['far_rel_pct'] = np.where(W['far_D'] > 0, (W['far_V-ext'] - W['far_D']) / W['far_D'] * 100, np.nan)
W.to_csv(f'{O}/E2_paired_by_seed.csv', index=False)
agg = dict(n=('seed', 'size'), far_D=('far_D', 'mean'), far_V=('far_V-ext', 'mean'), diff_pp=('far_diff_pp', 'mean'), rel_pct=('far_rel_pct', 'mean'),
           n_V_lower=('far_diff_pp', lambda x: int((x < 0).sum())), dRs_D=('dR_smoke_pp_D', 'mean'), dRs_V=('dR_smoke_pp_V-ext', 'mean'),
           dRf_D=('dR_fire_pp_D', 'mean'), dRf_V=('dR_fire_pp_V-ext', 'mean'), addFNs_D=('addFN_smoke_D', 'mean'), addFNs_V=('addFN_smoke_V-ext', 'mean'))
S = W.groupby(['dataset', 'state', 'detector', 'delta_pp']).agg(**agg).reset_index(); S.to_csv(f'{O}/E2_summary.csv', index=False)
V = OP[OP.feasible].groupby(['state', 'detector', 'method', 'delta_pp']).agg(val_far=('val_far', 'mean'), dRf=('val_dR_fire_pp', 'mean'), dRs=('val_dR_smoke_pp', 'mean'),
                                                                       tau_fire=('tau_fire', 'mean'), tau_smoke=('tau_smoke', 'mean')).reset_index()
V.to_csv(f'{O}/E2_val_summary.csv', index=False)
pd.set_option('display.width', 250)
for ds in ('p365', 'dtest', 'fasdd'):
    print('==', ds); print(S[S.dataset == ds].drop(columns=['dataset']).round(3).to_string(index=False))
print(V.round(4).to_string(index=False))
