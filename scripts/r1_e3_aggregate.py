#!/usr/bin/env python
"""Fire R1 E3 집계(문서 93 §3 등록 규칙). 판정 원장 work/e3/e3_judgments.jsonl(사용자 1인, AI 판정 없음)을 읽어
 (1) 층별 라벨 수·비율(Wilson 95% CI)·모집단 환산, (2) 확인된 비화재 부분집합의 두 조건 경보 수/같은 분모 = FAR(반복별·평균)을 낸다.
경보 집합은 r1_e3_build.py와 같은 방식으로 다시 만들고 60건 경보 수를 다시 대조한다.
사용: python scripts/r1_e3_aggregate.py <e3_judgments.jsonl> → runs/analysis_r1/e3/"""
import sys, json, os, numpy as np, pandas as pd
OUT = 'runs/analysis_r1/e3'
R = 'runs/detect/runs'; V2 = 'runs/verify_v2'; SEEDS = range(3, 8); DETS = ('waam', 'v8n')
cats = [l.split()[0] for l in open('data/places365/meta/categories_places365.txt')]
volc = {l.split()[0] for l in open('data/places365/meta/places365_val.txt') if cats[int(l.split()[1])] == '/v/volcano'}; assert len(volc) == 100
T = pd.read_csv('runs/analysis_43/far_runs_w87.csv').set_index('run')
CFG = json.load(open('runs/analysis_62/C3_04_final_config_261018s67.json'))['per_run_cond']
C305 = pd.read_csv('runs/analysis_62/C3_05_results_by_seed_261018s67.csv').set_index(['run', 'cond'])
def boxes(run):
    p = pd.read_parquet(f'{R}/{run}/eval/places365_c10/per_box.parquet'); p = p[(p.row_type == 'pred') & ~p.image_file.isin(volc)].copy()
    p['pred_idx'] = p.pred_idx.astype(int); return p[['image_file', 'pred_idx', 'pred_conf']]
alarm = {}; chk = []
for det in DETS:
    for s in SEEDS:
        for side, tag in (('G3600', 'nGc3600'), ('DUP3600', 'ndup3600')):
            run = f'{det}_dfireF1{tag}_s{s}_a5k'; p = boxes(run); alarm[('C1', det, s, side)] = set(p[p.pred_conf >= float(T.loc[run, 't_ref'])].image_file)
            chk.append(len(alarm[('C1', det, s, side)]) == int(T.loc[run, 'p365ex_alarm_t']))
        for comp, tag in (('C3-Base', ''), ('C3-HN3600', 'n3c3600')):
            run = f'{det}_dfireF1{tag}_s{s}_a5k'; p = boxes(run); p = p[p.pred_conf >= 0.25]
            v = pd.read_parquet(f'{V2}/{run}/scores_ext_places365_c10.parquet', columns=['image_file', 'pred_idx', 'v']); v['pred_idx'] = v.pred_idx.astype(int)
            p = p.merge(v, on=['image_file', 'pred_idx'], how='left', validate='one_to_one'); assert p.v.notna().all()
            c = p.pred_conf.values; cv = CFG[f'{run}|Vext']; g = np.where(c >= cv['u_d'], np.inf, c * p.v.values)
            for side, keep, key in (('D', c >= CFG[f'{run}|D']['t'], 'D'), ('V-ext', g >= cv['t'], 'Vext')):
                alarm[(comp, det, s, side)] = set(p[keep].image_file); chk.append(len(alarm[(comp, det, s, side)]) == int(C305.loc[(run, key), 'p365_alarm']))
assert len(chk) == 60 and all(chk); print('경보 수 재대조 60/60 일치')
J = pd.DataFrame([json.loads(l) for l in open(sys.argv[1])]); assert J.image_file.is_unique and len(J) == 352
lab = dict(zip(J.image_file, J.label))
POP = pd.read_csv(f'{OUT}/E3_population.csv'); S0 = pd.read_csv(f'{OUT}/E3_strata.csv').set_index('stratum')
sel = POP[POP.selected]; assert set(sel.image_file) == set(J.image_file)
def final(r):
    if isinstance(r.existing_label, str) and r.existing_label: return r.existing_label, r.existing_source
    if r.image_file in lab and r.selected: return lab[r.image_file], 'E3_new'
    if r.image_file in lab: return lab[r.image_file], 'E3_new_other_stratum'
    return 'unjudged', 'not_sampled'
POP[['final_label', 'label_source']] = POP.apply(lambda r: pd.Series(final(r)), axis=1)
POP.to_csv(f'{OUT}/E3_review_manifest.csv', index=False)
def wilson(k, n, z=1.959964):
    if n == 0: return np.nan, np.nan
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return max(0, c - h), min(1, c + h)
rows = []
for st, g in POP.groupby('stratum', sort=False):
    s0 = S0.loc[st]; U = int(s0.unjudged); smp = g[g.selected]; n = len(smp); assert n == s0.selected
    r = dict(stratum=st, population=len(g), existing_fire_smoke_F120=int((g.existing_source == 'F120').sum()), existing_non_fire=int((g.existing_source == 'units').sum()),
             unjudged=U, sampled=n)
    for L in ('non_fire', 'fire_smoke', 'ambiguous'):
        k = int((smp.final_label == L).sum()); lo, hi = wilson(k, n)
        r[f'{L}_n'] = k; r[f'{L}_p'] = k / n; r[f'{L}_lo95'] = lo; r[f'{L}_hi95'] = hi
        base = r['existing_fire_smoke_F120'] if L == 'fire_smoke' else (r['existing_non_fire'] if L == 'non_fire' else 0)
        r[f'{L}_pop_est'] = base + U * k / n; r[f'{L}_pop_lo95'] = base + U * lo; r[f'{L}_pop_hi95'] = base + U * hi
        r[f'{L}_pop_share'] = r[f'{L}_pop_est'] / len(g)
    rows.append(r)
SUM = pd.DataFrame(rows); SUM.to_csv(f'{OUT}/E3_summary.csv', index=False)
COMPS = {'C1': ('G3600', 'DUP3600'), 'C3-Base': ('D', 'V-ext'), 'C3-HN3600': ('D', 'V-ext')}
fr = []
for comp, (A, B) in COMPS.items():
    for det in DETS:
        g = POP[(POP.comparison == comp) & (POP.detector == det)].drop_duplicates('image_file')
        nf = set(g[g.final_label == 'non_fire'].image_file); M = len(nf)
        ex = dict(fire_smoke=int((g.final_label == 'fire_smoke').sum()), ambiguous=int((g.final_label == 'ambiguous').sum()), unjudged=int((g.final_label == 'unjudged').sum()))
        for s in SEEDS:
            a = len(alarm[(comp, det, s, A)] & nf); b = len(alarm[(comp, det, s, B)] & nf)
            fr.append(dict(comparison=comp, detector=det, seed=s, A=A, B=B, denom_non_fire=M, alarm_A=a, alarm_B=b, FAR_A=a / M, FAR_B=b / M,
                           diff_pp=100 * (b - a) / M, rel_pct=100 * (b - a) / a if a else np.nan, discordant_population=len(g),
                           excluded_fire_smoke=ex['fire_smoke'], excluded_ambiguous=ex['ambiguous'], excluded_unjudged=ex['unjudged']))
FAR = pd.DataFrame(fr)
m = FAR.groupby(['comparison', 'detector', 'A', 'B'], sort=False).agg(denom_non_fire=('denom_non_fire', 'first'), alarm_A=('alarm_A', 'mean'), alarm_B=('alarm_B', 'mean'),
     FAR_A=('FAR_A', 'mean'), FAR_B=('FAR_B', 'mean'), diff_pp=('diff_pp', 'mean'), discordant_population=('discordant_population', 'first'),
     excluded_fire_smoke=('excluded_fire_smoke', 'first'), excluded_ambiguous=('excluded_ambiguous', 'first'), excluded_unjudged=('excluded_unjudged', 'first')).reset_index()
m['rel_pct'] = 100 * (m.alarm_B - m.alarm_A) / m.alarm_A; m['seed'] = 'mean'; m['B_lower_seeds'] = FAR.assign(l=FAR.alarm_B < FAR.alarm_A).groupby(['comparison', 'detector'], sort=False).l.sum().values
pd.concat([FAR, m], ignore_index=True).to_csv(f'{OUT}/E3_FAR.csv', index=False)
pd.set_option('display.width', 250)
print(SUM[['stratum', 'population', 'existing_fire_smoke_F120', 'existing_non_fire', 'unjudged', 'sampled', 'non_fire_n', 'fire_smoke_n', 'fire_smoke_hi95', 'ambiguous_n', 'fire_smoke_pop_est', 'fire_smoke_pop_hi95']].round(3).to_string(index=False))
print(m[['comparison', 'detector', 'A', 'B', 'denom_non_fire', 'alarm_A', 'alarm_B', 'FAR_A', 'FAR_B', 'diff_pp', 'rel_pct', 'B_lower_seeds', 'excluded_fire_smoke', 'excluded_ambiguous', 'excluded_unjudged']].round(4).to_string(index=False))
