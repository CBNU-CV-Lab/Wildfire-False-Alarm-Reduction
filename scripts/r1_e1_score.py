#!/usr/bin/env python
"""Fire R1 E1 채점(문서 93 §1-4·1-5, 결과 열람 전 고정).
입력: far_rescore.py(7c25ac2a) 새 tag 출력 far_runs_<tag>.csv(t_ref·FAR·Recall, R_ref 고정), mAP = runs/detect/mapval_a5k/<run>_{dfire_test,fasdd_remap}.csv(best.pt + yolo val),
      실제 epoch = results.csv 행 수. A6000 run(④ 참고)은 far_rescore가 *_a5k만 읽으므로 같은 계산을 이 파일의 one_run()으로 한다(--check 로 기존 run 재현 확인).
대비(문서 43 §D): 블록 = det × seed, ln IAR 차이 평균·90% t CI, 동등 [1/1.15, 1.15] 안 / 차이 CI가 1 배제 / 미결. 0건 (a+0.5)/(N+1).
 ① A안(n3eq3600) − S3600(n3c3600) seed 3~5 [핵심]  ② 같은 비교 seed 3~7 [추가]  ③ B안(n3bal3600) − S3600 3~5·3~7 [추가]  ④ A6000 − A5000 S3600 WAAM s3 [참고, 값만]
사용: python scripts/r1_e1_score.py --tag e1_261215 [--check]  → runs/analysis_r1/e1/E1_*.csv, E1_summary.md"""
import argparse, glob, math, os, numpy as np, pandas as pd
from scipy import stats
ap = argparse.ArgumentParser(); ap.add_argument('--tag', required=True); ap.add_argument('--out', default='runs/analysis_r1/e1'); ap.add_argument('--check', action='store_true'); A = ap.parse_args()
R = 'runs/detect/runs'; OUT = A.out; MARGIN = math.log(1.15)
D = pd.read_csv(f'{OUT}/far_runs_{A.tag}.csv')
N = dict(p365ex=36400, fasdd=3995, dtest=2005)
cats = [l.split()[0][3:] for l in open('data/places365/meta/categories_places365.txt')]
p365 = {l.split()[0]: cats[int(l.split()[1])] for l in open('data/places365/meta/places365_val.txt')}
def rd(run, es, cols=None):
    f = f'{R}/{run}/eval/{es}/per_box.parquet'; return pd.read_parquet(f, columns=cols) if os.path.exists(f) and os.path.exists(f'{R}/{run}/eval/{es}/summary.json') else None
def recall_set(df):
    pr = df[df.row_type == 'pred']; tp = pr[pr.is_tp]; fn = df[df.is_fn]; out = {}
    for k, c in (('all', None), ('smoke', 0), ('fire', 1)):
        t = tp if c is None else tp[tp.pred_cls.astype(float) == c]; f = fn if c is None else fn[fn.gt_cls.astype(float) == c]
        out[k] = (np.sort(t.pred_conf.values)[::-1], len(t) + len(f))
    return out, pr
def rec(rs, k, t): return float((rs[k][0] >= t).sum()) / max(1, rs[k][1])
DT_NEG = None
def one_run(run, det, R_ref):
    """far_rescore.py의 run별 계산(Val t_ref, Places365-exVolc·FASDD 무화재·D-Fire Test 무화재 FAR, Recall)과 같은 식."""
    global DT_NEG
    v = rd(run, 'dfire_val_c10'); rs = recall_set(v)[0]; k = math.ceil(R_ref * rs['all'][1]); reach = k <= len(rs['all'][0]); t = float(rs['all'][0][k - 1]) if reach else 0.10
    row = dict(run=run, det=det, R_ref=R_ref, t_ref=t, reach=reach, R_val_t=rec(rs, 'all', t), R_val_fire_t=rec(rs, 'fire', t), R_val_smoke_t=rec(rs, 'smoke', t))
    p = rd(run, 'places365_c10'); pr = p[p.row_type == 'pred']; mx = pr.groupby('image_file').pred_conf.max(); ex = mx.index.map(p365.get) != 'volcano'
    row['p365ex_alarm_t'] = int(((mx >= t) & ex).sum())
    f = rd(run, 'fasdd_clean_val_remap_c10'); frs, fpr = recall_set(f); mx = fpr[fpr.image_file.str.startswith('neither')].groupby('image_file').pred_conf.max()
    row.update(fasdd_alarm_t=int((mx >= t).sum()), R_fasdd_t=rec(frs, 'all', t), R_fasdd_fire_t=rec(frs, 'fire', t), R_fasdd_smoke_t=rec(frs, 'smoke', t))
    d = rd(run, 'dfire_test_c10'); drs, dpr = recall_set(d)
    if DT_NEG is None:  # D-Fire Test 무화재 = 라벨 파일이 없거나 빈 이미지(far_rescore.py 51행과 같은 정의, 2,005장)
        def lbl_empty(q):
            lp = q.replace('/images/', '/labels/').rsplit('.', 1)[0] + '.txt'; return (not os.path.exists(lp)) or not open(lp).read().strip()
        DT_NEG = set(os.path.basename(q) for q in (l.strip() for l in open('data/lists/dfire_g2_test.txt')) if q and lbl_empty(q))
    mx = dpr[dpr.image_file.isin(DT_NEG)].groupby('image_file').pred_conf.max()
    row.update(dtest_alarm_t=int((mx >= t).sum()), R_test_t=rec(drs, 'all', t), R_test_fire_t=rec(drs, 'fire', t), R_test_smoke_t=rec(drs, 'smoke', t))
    for pb, n in N.items(): row[f'{pb}_far_t'] = row[f'{pb}_alarm_t'] / n
    return row
RREF = D.groupby('det').R_ref.first().to_dict()
if A.check:  # one_run()이 far_rescore 값을 그대로 재현하는지(S3600 s3 두 탐지기)
    for det in ('waam', 'v8n'):
        run = f'{det}_dfireF1n3c3600_s3_a5k'; a = one_run(run, det, RREF[det]); b = D.set_index('run').loc[run]
        bad = {k: (a[k], b[k]) for k in a if k in b.index and k not in ('run', 'det') and not np.isclose(float(a[k]), float(b[k]))}
        print('check', run, 'DT_NEG', len(DT_NEG), '불일치', bad); assert not bad and len(DT_NEG) == 2005
def epochs(run): f = f'{R}/{run}/results.csv'; return len(pd.read_csv(f)) if os.path.exists(f) else np.nan
def mAP(run, tr):
    f = f'runs/detect/mapval_a5k/{run}_{tr}.csv'
    if not os.path.exists(f): return np.nan, np.nan
    x = pd.read_csv(f).iloc[0]; return float(x.mAP50), float(x.mAP50_95)
COND = {'n3c3600': 'S3600(40:10:30:20)', 'n3eq3600': 'A안 S-alt3600(900×4)', 'n3bal3600': 'B안 S-alt3600(1051/446/1051/1052)'}
TEST = os.environ.get('E1_TEST_ALT')  # 검증 전용: A안 자리에 기존 tag를 넣어 far_rescore 대비 값과 같은지 본다
if TEST: COND = {'n3c3600': COND['n3c3600'], TEST: 'TEST'}
E = D[D.tag.isin(COND) & D.seed.between(3, 7)].copy()
a6 = 'waam_dfireF1n3c3600_s3_a6000'
if rd(a6, 'places365_c10') is not None:
    r = one_run(a6, 'waam', RREF['waam']); r.update(tag='n3c3600@A6000', seed=3); E = pd.concat([E, pd.DataFrame([r])], ignore_index=True); COND['n3c3600@A6000'] = 'S3600 A6000 학습(참고)'
rows = []
for x in E.itertuples():
    ep = epochs(x.run); m = {tr: mAP(x.run, tr) for tr in ('dfire_test', 'fasdd_remap')}
    for ds, pb, n, rf, rs_ in (('Places365-exVolc', 'p365ex', 36400, None, None), ('D-Fire Test', 'dtest', 2005, 'R_test_fire_t', 'R_test_smoke_t'), ('FASDD-UAV Val', 'fasdd', 3995, 'R_fasdd_fire_t', 'R_fasdd_smoke_t')):
        mm = m['dfire_test'] if ds == 'D-Fire Test' else m['fasdd_remap'] if ds == 'FASDD-UAV Val' else (np.nan, np.nan)
        rows.append(dict(detector=x.det, seed=x.seed, condition=COND[x.tag], tag=x.tag, run_id=x.run, dataset=ds, n_images=n, alarms=getattr(x, f'{pb}_alarm_t'),
                         IAR_FAR=getattr(x, f'{pb}_alarm_t') / n, recall_fire=getattr(x, rf) if rf else np.nan, recall_smoke=getattr(x, rs_) if rs_ else np.nan,
                         mAP50=mm[0], mAP50_95=mm[1], epochs=ep, t_ref=x.t_ref, R_ref=x.R_ref, val_recall_t=x.R_val_t))
RES = pd.DataFrame(rows); RES.to_csv(f'{OUT}/E1_results.csv', index=False)
IDX = {(r.det, r.tag, r.seed): r._asdict() for r in E.itertuples()}
def lf(r, pb):
    a = r[f'{pb}_alarm_t']; n = N[pb]; return math.log((a + 0.5) / (n + 1)) if a == 0 else math.log(a / n)
def contrast(a, b, pb, seeds, dets=('waam', 'v8n')):
    d = [lf(IDX[(det, a, s)], pb) - lf(IDX[(det, b, s)], pb) for det in dets for s in seeds if (det, a, s) in IDX and (det, b, s) in IDX]
    if len(d) < 2: return dict(n_blocks=len(d))
    d = np.array(d); m = d.mean(); h = stats.t.ppf(0.95, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d)); lo, hi = m - h, m + h
    v = '동등' if (lo >= -MARGIN and hi <= MARGIN) else '차이' if (lo > 0 or hi < 0) else '미결'
    return dict(n_blocks=len(d), pct=(math.exp(m) - 1) * 100, ci_lo_pct=(math.exp(lo) - 1) * 100, ci_hi_pct=(math.exp(hi) - 1) * 100, verdict=v, n_lower=int((d < 0).sum()),
                by_block=' '.join(f'{(math.exp(x) - 1) * 100:+.1f}' for x in d))
ALT = TEST or 'n3eq3600'
CT = [('① A안 − S3600 [핵심, 3 seed]', ALT, 'n3c3600', (3, 4, 5)), ('② A안 − S3600 [추가, 5 seed]', ALT, 'n3c3600', (3, 4, 5, 6, 7)),
      ('③ B안 − S3600 [추가, 3 seed]', 'n3bal3600', 'n3c3600', (3, 4, 5)), ('③ B안 − S3600 [추가, 5 seed]', 'n3bal3600', 'n3c3600', (3, 4, 5, 6, 7))]
crow = []
for name, a, b, seeds in CT:
    for pb in ('p365ex', 'dtest', 'fasdd'):
        for sc, dets in (('pooled', ('waam', 'v8n')), ('waam', ('waam',)), ('v8n', ('v8n',))):
            c = contrast(a, b, pb, seeds, dets); c.update(contrast=name, probe=pb, scope=sc, judged=(pb == 'p365ex' and sc == 'pooled'))
            if pb != 'p365ex' or sc != 'pooled': c.pop('verdict', None)
            crow.append(c)
if (('waam', 'n3c3600@A6000', 3) in IDX):
    x, y = IDX[('waam', 'n3c3600@A6000', 3)], IDX[('waam', 'n3c3600', 3)]
    for pb in ('p365ex', 'dtest', 'fasdd'):
        crow.append(dict(contrast='④ A6000 − A5000 S3600 WAAM s3 [참고]', probe=pb, scope='waam', n_blocks=1, pct=(x[f'{pb}_alarm_t'] / y[f'{pb}_alarm_t'] - 1) * 100 if y[f'{pb}_alarm_t'] else np.nan, judged=False))
CON = pd.DataFrame(crow); CON.to_csv(f'{OUT}/E1_contrasts.csv', index=False)
# 같은 seed 짝 표(절대값·차이 %p·상대 %), 보조 지표 포함
P = []
for alt in ((TEST,) if TEST else ('n3eq3600', 'n3bal3600')):
    for det in ('waam', 'v8n'):
        for s in range(3, 8):
            if (det, alt, s) not in IDX or (det, 'n3c3600', s) not in IDX: continue
            a, b = RES[(RES.tag == alt) & (RES.detector == det) & (RES.seed == s)].set_index('dataset'), RES[(RES.tag == 'n3c3600') & (RES.detector == det) & (RES.seed == s)].set_index('dataset')
            for ds in a.index:
                for col in ('IAR_FAR', 'recall_fire', 'recall_smoke', 'mAP50', 'mAP50_95'):
                    va, vb = a.loc[ds, col], b.loc[ds, col]
                    if pd.isna(va) or pd.isna(vb): continue
                    P.append(dict(alt=COND[alt], tag=alt, detector=det, seed=s, core=(alt == ALT and s <= 5), dataset=ds, metric=col, S3600=vb, alt_value=va, diff_pp=100 * (va - vb), rel_pct=100 * (va / vb - 1) if vb else np.nan))
PA = pd.DataFrame(P); PA.to_csv(f'{OUT}/E1_paired_by_seed.csv', index=False)
if len(PA):
    SM = PA.groupby(['alt', 'core', 'detector', 'dataset', 'metric']).agg(n=('seed', 'size'), seeds=('seed', lambda s: ' '.join(map(str, sorted(s)))), S3600=('S3600', 'mean'), alt_value=('alt_value', 'mean'),
                                                                        diff_pp=('diff_pp', 'mean'), diff_min=('diff_pp', 'min'), diff_max=('diff_pp', 'max'), rel_pct=('rel_pct', 'mean')).reset_index()
    SM.to_csv(f'{OUT}/E1_summary.csv', index=False)
pd.set_option('display.width', 250)
print(CON[CON.scope == 'pooled'].reindex(columns=['contrast', 'probe', 'n_blocks', 'pct', 'ci_lo_pct', 'ci_hi_pct', 'verdict', 'n_lower', 'by_block']).round(1).to_string(index=False))
print(RES.groupby(['tag', 'detector', 'dataset']).agg(n=('seed', 'size'), IAR=('IAR_FAR', 'mean'), Rf=('recall_fire', 'mean'), Rs=('recall_smoke', 'mean'), mAP50=('mAP50', 'mean'), ep=('epochs', 'mean')).round(4).to_string())
