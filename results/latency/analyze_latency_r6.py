#!/usr/bin/env python3
"""latency r6(10/30, DEF/V-in/C+V-in/V-ext/C+V-ext 교차 6반복) 분석. 지표 정의는 ../latency_r5_261029/analyze_latency_r4r5.py 와 같다(t_add, pairDiff, medDiff, per_call). 재측정 없음.
사용: python3 -I analyze_latency_r6.py"""
import os, hashlib, json, pandas as pd, numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__))); pd.set_option('display.width', 260); pd.set_option('display.max_columns', 40)
md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()[:8]
D = pd.read_csv('r6/latency_per_image_ch11_r6.csv'); rows = []
for (name, k), g in D.groupby(['name', 'rep'], sort=False):
    d = g[g.pipeline == 'Detector-Default'].set_index('i'); ndef = int(d.n_det.sum())
    rows.append(dict(rep=k, name=name, pipeline='Detector-Default', total_mean=d.t_total.mean(), total_sd=d.t_total.std(ddof=1), total_med=d.t_total.median(), total_p95=d.t_total.quantile(.95), det_mean=d.t_det.mean(), n_det_DEF=ndef))
    for pipe in ['V-in', 'C+V-in', 'V-ext', 'C+V-ext']:
        v = g[g.pipeline == pipe].set_index('i'); c = v[v.n_calls > 0]; nc = v[v.n_calls == 0]; pdf = (v.t_total - d.t_total)
        rows.append(dict(rep=k, name=name, pipeline=pipe, total_mean=v.t_total.mean(), total_sd=v.t_total.std(ddof=1), total_med=v.t_total.median(), total_p95=v.t_total.quantile(.95), det_mean=v.t_det.mean(), n_det_DEF=ndef,
                         add_all_mean=v.t_add.mean(), add_all_med=v.t_add.median(), add_all_p95=v.t_add.quantile(.95), n_called=len(c), add_called_mean=c.t_add.mean(), add_called_med=c.t_add.median(), add_called_p95=c.t_add.quantile(.95), n_nocall=len(nc), add_nocall_med=nc.t_add.median(),
                         calls_total=int(v.n_calls.sum()), calls_per_img=v.n_calls.sum() / len(v), calls_per_det=v.n_calls.sum() / max(1, ndef), per_call_ms=v.t_add.sum() / max(1, v.n_calls.sum()),
                         medDiff=v.t_total.median() - d.t_total.median(), pairDiff_med=pdf.median(), pairDiff_mean=pdf.mean(), add_pct_of_DEFmean=v.t_add.mean() / d.t_total.mean() * 100))
R = pd.DataFrame(rows); R.to_csv('latency_r6_per_rep_261030.csv', index=False)
P = R[R.pipeline != 'Detector-Default'].groupby(['name', 'pipeline']).agg(n_rep=('rep', 'size'), add_all_mean_avg=('add_all_mean', 'mean'), add_all_mean_min=('add_all_mean', 'min'), add_all_mean_max=('add_all_mean', 'max'), add_called_mean_avg=('add_called_mean', 'mean'), add_called_med_avg=('add_called_med', 'mean'),
                                                                        per_call_avg=('per_call_ms', 'mean'), per_call_min=('per_call_ms', 'min'), per_call_max=('per_call_ms', 'max'), pairDiff_mean_avg=('pairDiff_mean', 'mean'), pairDiff_mean_min=('pairDiff_mean', 'min'), pairDiff_mean_max=('pairDiff_mean', 'max'),
                                                                        pairDiff_med_avg=('pairDiff_med', 'mean'), medDiff_min=('medDiff', 'min'), medDiff_max=('medDiff', 'max'), calls_per_img=('calls_per_img', 'first'), calls_per_det=('calls_per_det', 'first'), n_called=('n_called', 'first'), add_pct=('add_pct_of_DEFmean', 'mean')).reset_index()
dd = R[R.pipeline == 'Detector-Default'].groupby('name').agg(DEF_mean_avg=('total_mean', 'mean'), DEF_mean_min=('total_mean', 'min'), DEF_mean_max=('total_mean', 'max'), DEF_med_avg=('total_med', 'mean')).reset_index(); P = P.merge(dd, on='name'); P.to_csv('latency_r6_pooled_261030.csv', index=False)
print(P.round(3).to_string(index=False))
G = pd.read_csv('r6/latency_gpulog_ch11_r6.csv'); q = G.q.str.split(', ', expand=True); q.columns = ['ts', 'sm_MHz', 'mem_MHz', 'pstate', 'power_W', 'temp_C', 'util', 'mem_used'][:q.shape[1]]; G = pd.concat([G.drop(columns='q'), q], axis=1); G.to_csv('latency_r6_gpulog_parsed_261030.csv', index=False)
print('GPU samples', len(G), 'pstate', G.pstate.value_counts().to_dict(), 'sm', G.sm_MHz.min(), G.sm_MHz.max())
e = json.load(open('r6/latency_ch11_r6.json'))['env']; print({k: e[k] for k in ['start', 'end', 'cuda_visible', 'list_md5', 'config_md5', 'script_md5', 'order_per_rep']})
# r5 비교(같은 파이프라인 V-ext)
P5 = pd.read_csv('../latency_r5_261029/latency_r4r5_pooled_261029.csv'); P5 = P5[P5.group.str.startswith('r5')][['name', 'pipeline', 'add_all_mean_avg', 'per_call_avg', 'DEF_total_mean_avg']].rename(columns={'add_all_mean_avg': 'r5_add', 'per_call_avg': 'r5_per_call', 'DEF_total_mean_avg': 'r5_DEF'})
print(P.merge(P5, on=['name', 'pipeline'])[['name', 'pipeline', 'add_all_mean_avg', 'r5_add', 'per_call_avg', 'r5_per_call', 'DEF_mean_avg', 'r5_DEF']].round(3).to_string(index=False))
print('files', {f: md5(f) for f in ['latency_r6_per_rep_261030.csv', 'latency_r6_pooled_261030.csv', 'latency_r6_gpulog_parsed_261030.csv']})
