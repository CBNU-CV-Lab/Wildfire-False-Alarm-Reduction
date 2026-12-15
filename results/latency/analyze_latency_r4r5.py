#!/usr/bin/env python3
"""latency r4(r4·r4b·r4c, 10/29 19:15~19:17)·r5(10/29 21:52, 교차 순서 6반복) 원자료 분석. 재측정 없음. 2026-10-29.
지표 정의(이름 구분):
  t_add      = t_crop + t_ver + t_fuse : 같은 패스 안에서 직접 계측한 검증기 가산 시간(이미지별). 탐지기 시간 변동과 무관.
  pairDiff   = t_total(pipe, i) − t_total(DEF, i) : 같은 이미지·같은 반복의 두 파이프라인 총시간 차이 → 'pairDiff 중앙값(median of per-image differences)' / 'pairDiff 평균'
  medDiff    = median(t_total pipe) − median(t_total DEF) : '두 파이프라인 중앙값의 차이'(문서 91 §3이 쓴 값)
  per_call   = Σ t_add / Σ n_calls : 검증기 1회 호출당 시간
  호출/이미지 = Σ n_calls / 300 ; 호출/검출 = Σ n_calls / Σ n_det(DEF)
사용: python3 -I analyze_latency_r4r5.py  (입력: ../hpwren_eval_261029/latency_r4/*.csv, ./r5/*.csv)"""
import os, hashlib, pandas as pd, numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)))
pd.set_option('display.width', 260); pd.set_option('display.max_columns', 40)
md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()[:8]
def load(rep):
    if rep.startswith('r4'):
        D = pd.read_csv(f'../hpwren_eval_261029/latency_r4/latency_per_image_ch11_{rep}.csv'); D['rep_k'] = 0; D['design'] = 'r4(순차: DEF→V-ext→C+V-ext, warm-up 50장)'
    else:
        D = pd.read_csv('r5/latency_per_image_ch11_r5.csv'); D = D.rename(columns={'rep': 'rep_k'}); D['design'] = 'r5(이미지 단위 교차, 순열 순서, 전 이미지 warm-up)'
    D['t_add'] = D.t_crop + D.t_ver + D.t_fuse; D['batch'] = rep
    return D
rows, pair_rows = [], []
for rep in ['r4', 'r4b', 'r4c', 'r5']:
    D = load(rep)
    for (name, k), g in D.groupby(['name', 'rep_k'], sort=False):
        d = g[g.pipeline == 'Detector-Default'].set_index('i')
        ndef = int(d.n_det.sum())
        rows.append(dict(batch=rep, rep=k, name=name, pipeline='Detector-Default', n_img=len(d), total_mean=d.t_total.mean(), total_sd=d.t_total.std(ddof=1), total_med=d.t_total.median(), total_p95=d.t_total.quantile(.95),
                         det_mean=d.t_det.mean(), det_med=d.t_det.median(), n_det_DEF=ndef))
        for pipe in ['V-ext', 'C+V-ext']:
            v = g[g.pipeline == pipe].set_index('i'); c = v[v.n_calls > 0]; nc = v[v.n_calls == 0]; pd_ = (v.t_total - d.t_total).dropna()
            rows.append(dict(batch=rep, rep=k, name=name, pipeline=pipe, n_img=len(v), total_mean=v.t_total.mean(), total_sd=v.t_total.std(ddof=1), total_med=v.t_total.median(), total_p95=v.t_total.quantile(.95),
                             det_mean=v.t_det.mean(), det_med=v.t_det.median(), n_det_DEF=ndef,
                             add_all_mean=v.t_add.mean(), add_all_med=v.t_add.median(), add_all_p95=v.t_add.quantile(.95),
                             n_called=len(c), add_called_mean=c.t_add.mean(), add_called_med=c.t_add.median(), add_called_p95=c.t_add.quantile(.95),
                             n_nocall=len(nc), add_nocall_mean=nc.t_add.mean(), add_nocall_med=nc.t_add.median(),
                             calls_total=int(v.n_calls.sum()), calls_per_img=v.n_calls.sum() / len(v), calls_per_det=v.n_calls.sum() / max(1, ndef), per_call_ms=v.t_add.sum() / max(1, v.n_calls.sum()),
                             medDiff=v.t_total.median() - d.t_total.median(), pairDiff_med=pd_.median(), pairDiff_mean=pd_.mean(), pairDiff_p95=pd_.quantile(.95),
                             pairDiff_called_med=(c.t_total - d.t_total.loc[c.index]).median(), pairDiff_nocall_med=(nc.t_total - d.t_total.loc[nc.index]).median(),
                             add_pct_of_DEFmean=v.t_add.mean() / d.t_total.mean() * 100))
R = pd.DataFrame(rows); R.to_csv('latency_r4r5_per_rep_261029.csv', index=False)
# r5 pooled (6 reps) + r4 3-batch pooled
P = R[R.pipeline != 'Detector-Default'].copy(); P['group'] = np.where(P.batch == 'r5', 'r5(6 rep)', 'r4(3 batch)')
agg = P.groupby(['group', 'name', 'pipeline']).agg(n_rep=('rep', 'size'), add_all_mean_avg=('add_all_mean', 'mean'), add_all_mean_min=('add_all_mean', 'min'), add_all_mean_max=('add_all_mean', 'max'),
                                                  add_called_mean_avg=('add_called_mean', 'mean'), add_called_med_avg=('add_called_med', 'mean'), per_call_avg=('per_call_ms', 'mean'), per_call_min=('per_call_ms', 'min'), per_call_max=('per_call_ms', 'max'),
                                                  pairDiff_med_avg=('pairDiff_med', 'mean'), pairDiff_med_min=('pairDiff_med', 'min'), pairDiff_med_max=('pairDiff_med', 'max'),
                                                  pairDiff_mean_avg=('pairDiff_mean', 'mean'), pairDiff_mean_min=('pairDiff_mean', 'min'), pairDiff_mean_max=('pairDiff_mean', 'max'),
                                                  medDiff_avg=('medDiff', 'mean'), medDiff_min=('medDiff', 'min'), medDiff_max=('medDiff', 'max'),
                                                  DEF_mean_min=('det_mean', 'min'), DEF_mean_max=('det_mean', 'max'), calls_per_img=('calls_per_img', 'first'), calls_per_det=('calls_per_det', 'first'), n_called=('n_called', 'first')).reset_index()
# DEF total per group
Dd = R[R.pipeline == 'Detector-Default'].copy(); Dd['group'] = np.where(Dd.batch == 'r5', 'r5(6 rep)', 'r4(3 batch)')
dd = Dd.groupby(['group', 'name']).agg(DEF_total_mean_avg=('total_mean', 'mean'), DEF_total_mean_min=('total_mean', 'min'), DEF_total_mean_max=('total_mean', 'max'), DEF_total_med_min=('total_med', 'min'), DEF_total_med_max=('total_med', 'max')).reset_index()
agg = agg.merge(dd, on=['group', 'name']); agg['add_pct_of_DEF_avg'] = agg.add_all_mean_avg / agg.DEF_total_mean_avg * 100
agg.to_csv('latency_r4r5_pooled_261029.csv', index=False)
print('== per-rep (r5) =='); print(R[R.batch == 'r5'][['rep', 'name', 'pipeline', 'total_mean', 'total_sd', 'total_med', 'det_mean', 'add_all_mean', 'add_called_mean', 'n_called', 'calls_total', 'per_call_ms', 'medDiff', 'pairDiff_med', 'pairDiff_mean']].round(3).to_string(index=False))
print('\n== pooled =='); print(agg.round(3).to_string(index=False))
# r5 position effect: does t_det depend on position within image (pos 0/1/2)?
D5 = load('r5'); pos = D5.groupby(['name', 'pipeline', 'pos']).t_det.mean().unstack('pos').round(3); print('\n== r5 t_det mean by position in image (0=first) =='); print(pos.to_string())
# GPU log
G = pd.read_csv('r5/latency_gpulog_ch11_r5.csv'); q = G.q.str.split(', ', expand=True); q.columns = ['ts', 'sm_MHz', 'mem_MHz', 'pstate', 'power_W', 'temp_C', 'util', 'mem_used'][:q.shape[1]]
G = pd.concat([G.drop(columns='q'), q], axis=1); G.to_csv('latency_r5_gpulog_parsed_261029.csv', index=False)
print('\n== r5 GPU clock samples (sm MHz) =='); print(G.groupby(['name']).sm_MHz.agg(['min', 'max', 'nunique']).to_string()); print(G.pstate.value_counts().to_dict(), '| power', G.power_W.min(), '~', G.power_W.max())
# r4 json env: GPU state only util/mem at start/end
print('\nfiles:', {f: md5(f) for f in ['latency_r4r5_per_rep_261029.csv', 'latency_r4r5_pooled_261029.csv', 'latency_r5_gpulog_parsed_261029.csv']})
