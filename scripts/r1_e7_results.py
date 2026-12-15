#!/usr/bin/env python
"""Fire R1 E7 결과 연결(문서 93 §7, 12/14 사용자 결정: 같은 적격 pool로 보고 새 학습 없음).
입력: runs/analysis_43/far_runs_w87.csv(C1 운용점 t_ref, 재계산 없음). 블록 = det × seed 3·4.
출력: runs/analysis_r1/e7/E7_results.csv(run별 값 + 같은 det·seed HARD − RAND 차이), E7_summary.csv(표본 간 변동 vs 학습 seed 변동)"""
import numpy as np, pandas as pd
T = pd.read_csv('runs/analysis_43/far_runs_w87.csv')
SAMP = {'nGH1000': 'HARD', 'nGc1000': 'RAND_G1000', 'nGc1000rA': 'RAND_rA', 'nGc1000rB': 'RAND_rB', 'nGc1000rC': 'RAND_rC'}
M = {'p365ex_far_t': 'Places365-exVolc IAR', 'dtest_far_t': 'D-Fire Test 비화재 FAR', 'fasdd_far_t': 'FASDD 비화재 FAR',
     'R_val_t': 'D-Fire Val Recall', 'R_test_t': 'D-Fire Test Recall', 'R_test_fire_t': 'Test fire Recall', 'R_test_smoke_t': 'Test smoke Recall',
     'R_fasdd_t': 'FASDD Recall', 'R_fasdd_fire_t': 'FASDD fire Recall', 'R_fasdd_smoke_t': 'FASDD smoke Recall'}
X = T[T.tag.isin(SAMP) & T.det.isin(['waam', 'v8n']) & T.seed.isin([3, 4])].copy(); X['sample_id'] = X.tag.map(SAMP)
assert len(X) == 20, len(X)
cols = ['run', 'det', 'seed', 'sample_id', 't_ref', 'p365ex_alarm_t', 'dtest_alarm_t', 'fasdd_alarm_t'] + list(M)
R = X[cols].rename(columns={'det': 'detector', 'seed': 'training_seed'}).sort_values(['detector', 'training_seed', 'sample_id'])
H = R[R.sample_id == 'HARD'].set_index(['detector', 'training_seed'])
for k in M:
    R[f'd_{k}_vs_HARD_pp'] = [(h - v) * 100 for h, v in zip(H.loc[list(zip(R.detector, R.training_seed)), k].values, R[k].values)]
R['condition'] = np.where(R.sample_id == 'HARD', 'HARD(G)', 'RAND(G)')
R.to_csv('runs/analysis_r1/e7/E7_results.csv', index=False)
out = []
for det in ('waam', 'v8n'):
    Z = R[R.detector == det]; RA = Z[Z.sample_id != 'HARD']
    for k, lab in M.items():
        hard = Z[Z.sample_id == 'HARD'].set_index('training_seed')[k]
        rnd = RA.pivot(index='sample_id', columns='training_seed', values=k)
        out.append(dict(detector=det, metric=lab, col=k,
                        HARD_s3=hard[3], HARD_s4=hard[4], RAND_mean_s3=rnd[3].mean(), RAND_mean_s4=rnd[4].mean(),
                        RAND_min=rnd.values.min(), RAND_max=rnd.values.max(),
                        between_sample_range_pp_s3=(rnd[3].max() - rnd[3].min()) * 100, between_sample_range_pp_s4=(rnd[4].max() - rnd[4].min()) * 100,
                        between_sample_sd_pp=float(np.mean([rnd[3].std(ddof=1), rnd[4].std(ddof=1)]) * 100),
                        seed_diff_abs_pp_mean=float((rnd[4] - rnd[3]).abs().mean() * 100), seed_diff_HARD_pp=(hard[4] - hard[3]) * 100,
                        HARD_minus_RANDmean_pp_s3=(hard[3] - rnd[3].mean()) * 100, HARD_minus_RANDmean_pp_s4=(hard[4] - rnd[4].mean()) * 100,
                        HARD_below_all_RAND_s3=bool(hard[3] < rnd[3].min()), HARD_below_all_RAND_s4=bool(hard[4] < rnd[4].min()),
                        HARD_rel_pct_vs_RANDmean=float(np.mean([(hard[s] - rnd[s].mean()) / rnd[s].mean() * 100 for s in (3, 4)]))))
S = pd.DataFrame(out); S.to_csv('runs/analysis_r1/e7/E7_summary.csv', index=False)
pd.set_option('display.width', 250)
print(S[S.col.isin(['p365ex_far_t', 'dtest_far_t', 'fasdd_far_t', 'R_test_t', 'R_fasdd_smoke_t'])][['detector', 'metric', 'HARD_s3', 'HARD_s4', 'RAND_mean_s3', 'RAND_mean_s4', 'RAND_min', 'RAND_max', 'between_sample_sd_pp', 'seed_diff_abs_pp_mean', 'HARD_rel_pct_vs_RANDmean', 'HARD_below_all_RAND_s3', 'HARD_below_all_RAND_s4']].round(4).to_string(index=False))
