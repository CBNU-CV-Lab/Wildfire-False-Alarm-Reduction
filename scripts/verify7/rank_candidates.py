#!/usr/bin/env python
"""7.4.4 / 7.4.6 / 7.4.7 순위·선택 + 7.5.3~7.5.4 문맥 통제 지표. 입력 = fuse_eval result.json 들 (기본: runs/verify7/fuse/*/result.json).
후보 q = (backbone, crop_ratio, cond). 반올림 전 값으로 계산(7.4.4). FP_Default=0 이면 감소율 N/A.
사용:
  --stage backbone            : ratio 2.0·Full 후보(1~3), seed 0, 두 detector → 기준 backbone
  --stage crop --bb r18       : 기준 backbone·Full, ratio 4종(2.0 재사용), seed 0 → 기준 crop
  --stage seed0               : 후보 1~7 (Context-only 제외), seed 0 → 상위 2
  --stage seed1 --cands r18:1.5:full effb0:2.0:full : seed 0·1 × 2 det = 8 Recall 조건, 4 감소율 평균 → Q*
  --stage seed2 --cands <Q*>  : seed 0·1·2 detector별 mean ± sd (재선택 없음)
  --stage context [--bb r18 --ratio 1.5] : 7.5.3 문맥 추가 효과, 7.5.4 배경 의존 비율 (동일 det-seed)
출력: runs/verify7/rank/<stage>_<MMDD>.csv + 화면 표. 조건 충족 후보 부족 시 선택하지 않고 전체 표만 출력(7.4.5·7.4.6)."""
import argparse, glob, json, os, time
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--stage', required=True, choices=['backbone', 'crop', 'seed0', 'seed1', 'seed2', 'context'])
ap.add_argument('--results', nargs='+', default=['runs/verify7/fuse/*/result.json']); ap.add_argument('--out_dir', default='runs/verify7/rank')
ap.add_argument('--bb'); ap.add_argument('--ratio', type=float); ap.add_argument('--cands', nargs='*', help='backbone:ratio:cond')
ap.add_argument('--dr_limit', type=float, default=1.0); ap.add_argument('--dets', nargs='+', default=['YOLOv8n', 'WAE-YOLO'])
A = ap.parse_args(); os.makedirs(A.out_dir, exist_ok=True)

rows = []
for f in sorted({g for pat in A.results for g in glob.glob(pat)}):
    r = json.load(open(f)); fp0 = r['base']['fp']
    rows.append(dict(det=r['detector'], seed=int(r['seed']), backbone=r['backbone'], ratio=float(r['ratio']), cond=r['cond'], n_params=r.get('n_params', np.nan),
                     fp_default=fp0, fp_after=r['after']['fp'], rate=(fp0 - r['after']['fp']) / fp0 * 100 if fp0 else np.nan,
                     dR_fire=r['dR_fire_pp'], dR_smoke=r['dR_smoke_pp'], tau=r['tau_cmp'], ckpt=os.path.basename(r['ckpt']), src=f))
R = pd.DataFrame(rows)
if R.empty: raise SystemExit('result.json 없음')
R = R.sort_values(['det', 'seed', 'backbone', 'ratio', 'cond']).drop_duplicates(['det', 'seed', 'backbone', 'ratio', 'cond'], keep='last')
key = ['backbone', 'ratio', 'cond']
def label(k): return f'{k[0]}/{k[1]:.1f}x/{k[2]}'
def parse_c(s): b, r, c = s.split(':'); return (b, float(r), c)

def rank_seed0(sub, tag):
    """7.4.4: 두 detector seed 0. 필터(ΔR 각 ≤1.0, 감소율 ≥0 둘 다) → 평균 감소율 desc → min 감소율 desc → max ΔR asc → params asc → ratio asc"""
    out = []
    for k, g in sub[sub.seed == 0].groupby(key):
        g = g.set_index('det')
        if not all(d in g.index for d in A.dets):
            out.append(dict(cand=label(k), **dict(zip(key, k)), status=f'incomplete ({list(g.index)})')); continue
        rates = [g.loc[d, 'rate'] for d in A.dets]; dRs = [g.loc[d, c] for d in A.dets for c in ('dR_fire', 'dR_smoke')]
        ok_r = all(x <= A.dr_limit for x in dRs); ok_fp = all((not np.isnan(x)) and x >= 0 for x in rates)
        out.append(dict(cand=label(k), **dict(zip(key, k)), **{f'rate_{d}': g.loc[d, 'rate'] for d in A.dets},
                        **{f'dRf_{d}': g.loc[d, 'dR_fire'] for d in A.dets}, **{f'dRs_{d}': g.loc[d, 'dR_smoke'] for d in A.dets},
                        mean_rate=float(np.mean(rates)), min_rate=float(np.min(rates)), max_dR=float(np.max(dRs)), n_params=int(g.n_params.max()),
                        recall_ok=ok_r, fp_ok=ok_fp, status='eligible' if ok_r and ok_fp else ('recall>1.0pp' if not ok_r else 'fp_rate<0')))
    T = pd.DataFrame(out)
    if 'mean_rate' in T:
        T['_np'] = T.n_params.fillna(1e12)
        T = T.sort_values(['status', 'mean_rate', 'min_rate', 'max_dR', '_np', 'ratio'], ascending=[False, False, False, True, True, True], key=lambda s: s if s.name != 'status' else (s == 'eligible'))
        T = T.drop(columns='_np'); T.insert(0, 'rank', [i + 1 if s == 'eligible' else '' for i, s in enumerate(T.status)])
    return T

def rank_seed1(sub, cands):
    """7.4.6: seed 0·1 × 2 det. 8 Recall 조건 ≤1.0 ∧ 4 감소율 ≥0 → 평균4 desc → min4 desc → seed 차이 asc → max ΔR asc → params → ratio"""
    out = []
    for k in cands:
        g = sub[(sub.backbone == k[0]) & (sub.ratio == k[1]) & (sub.cond == k[2]) & (sub.seed.isin([0, 1]))].set_index(['det', 'seed'])
        need = [(d, s) for d in A.dets for s in (0, 1)]
        if not all(i in g.index for i in need):
            out.append(dict(cand=label(k), status=f'incomplete ({len(g)}/4)')); continue
        rates = {i: g.loc[i, 'rate'] for i in need}; dRs = [g.loc[i, c] for i in need for c in ('dR_fire', 'dR_smoke')]
        gap = np.mean([abs(rates[(d, 0)] - rates[(d, 1)]) for d in A.dets])
        ok_r = all(x <= A.dr_limit for x in dRs); ok_fp = all(v >= 0 for v in rates.values())
        out.append(dict(cand=label(k), **dict(zip(key, k)), **{f'rate_{d}_s{s}': rates[(d, s)] for d, s in need}, mean4=float(np.mean(list(rates.values()))),
                        min4=float(min(rates.values())), seed_gap=float(gap), max_dR=float(max(dRs)), n_params=int(g.n_params.max()), recall_ok=ok_r, fp_ok=ok_fp,
                        status='eligible' if ok_r and ok_fp else ('recall>1.0pp' if not ok_r else 'fp_rate<0')))
    T = pd.DataFrame(out)
    if 'mean4' in T:
        T['_e'] = T.status == 'eligible'; T['_np'] = T.n_params.fillna(1e12)
        T = T.sort_values(['_e', 'mean4', 'min4', 'seed_gap', 'max_dR', '_np', 'ratio'], ascending=[False, False, False, True, True, True, True]).drop(columns=['_e', '_np'])
        T.insert(0, 'rank', [i + 1 if s == 'eligible' else '' for i, s in enumerate(T.status)])
    return T

pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
mmdd = time.strftime('%m%d'); path = os.path.join(A.out_dir, f'{A.stage}_{mmdd}.csv')
if A.stage == 'backbone':
    T = rank_seed0(R[(R.ratio == 2.0) & (R.cond == 'full')], 'backbone'); sel = T[T.status == 'eligible'].head(1)
    print(T.round(3).to_string(index=False)); print('\n기준 backbone →', sel.cand.iloc[0] if len(sel) else '조건 충족 후보 없음 → 지도교수 보고 (7.4.5)')
elif A.stage == 'crop':
    assert A.bb, '--bb 기준 backbone'; T = rank_seed0(R[(R.backbone == A.bb) & (R.cond == 'full')], 'crop'); sel = T[T.status == 'eligible'].head(1)
    print(T.round(3).to_string(index=False)); print('\n기준 crop →', sel.cand.iloc[0] if len(sel) else '조건 충족 후보 없음 → 지도교수 보고')
elif A.stage == 'seed0':
    T = rank_seed0(R[R.cond != 'ctxonly'], 'seed0'); sel = T[T.status == 'eligible'].head(2)
    print(T.round(3).to_string(index=False)); print(f'\n후보 수 {len(T)} (Context-only 제외) | 상위 2 →', list(sel.cand) if len(sel) == 2 else f'조건 충족 {len(sel)}개 → 임의 추가 금지, 전체 표 지도교수 보고 (7.4.5)')
    print('seed1 인자: --cands ' + ' '.join(f'{b}:{r}:{c}' for b, r, c in sel[key].itertuples(index=False)))
elif A.stage == 'seed1':
    assert A.cands and len(A.cands) == 2, '--cands 2개'; T = rank_seed1(R, [parse_c(c) for c in A.cands]); sel = T[T.status == 'eligible'].head(1)
    print(T.round(3).to_string(index=False)); print('\nQ* →', sel.cand.iloc[0] if len(sel) else '두 후보 모두 조건 미충족 → 임의 선택 금지, 지도교수 보고 (7.4.6)')
elif A.stage == 'seed2':
    assert A.cands and len(A.cands) == 1; k = parse_c(A.cands[0])
    g = R[(R.backbone == k[0]) & (R.ratio == k[1]) & (R.cond == k[2])].sort_values(['det', 'seed'])
    print(g[['det', 'seed', 'fp_default', 'fp_after', 'rate', 'dR_fire', 'dR_smoke', 'tau', 'ckpt']].round(4).to_string(index=False))
    T = g.groupby('det').agg(n=('seed', 'count'), rate_mean=('rate', 'mean'), rate_sd=('rate', lambda s: s.std(ddof=1)), dRf_mean=('dR_fire', 'mean'), dRf_sd=('dR_fire', lambda s: s.std(ddof=1)),
                             dRs_mean=('dR_smoke', 'mean'), dRs_sd=('dR_smoke', lambda s: s.std(ddof=1)), recall_ok_all=('dR_fire', lambda s: bool((s <= A.dr_limit).all())), fp_ok_all=('rate', lambda s: bool((s >= 0).all()))).reset_index()
    print('\nQ* =', label(k), '(seed 0·1·2 detector별 mean ± sd, ddof=1)'); print(T.round(3).to_string(index=False))
elif A.stage == 'context':
    out = []
    for (d, s, b, r), g in R.groupby(['det', 'seed', 'backbone', 'ratio']):
        if A.bb and b != A.bb: continue
        if A.ratio and r != A.ratio: continue
        g = g.set_index('cond')
        if not {'full', 'masked', 'ctxonly'} <= set(g.index): continue
        fu, ma, co = g.loc['full', 'rate'], g.loc['masked', 'rate'], g.loc['ctxonly', 'rate']
        out.append(dict(det=d, seed=s, backbone=b, ratio=r, rate_full=fu, rate_masked=ma, rate_ctxonly=co, context_effect_pp=fu - ma, background_ratio=(co / fu) if fu > 0 else np.nan,
                        note='' if fu > 0 else 'full<=0 → N/A'))
    T = pd.DataFrame(out); print(T.round(3).to_string(index=False) if len(T) else '세 조건이 모두 있는 det-seed 없음')
T.to_csv(path, index=False); print('->', path)
