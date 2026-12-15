#!/usr/bin/env python
"""문서 43 §D — 무화재 이미지 오경보율(FAR) @ 고정 recall 재채점. A5000 세대(`*_a5k`) run 전부.

정의(문서 43 사전 등록 그대로, 결과를 보고 바꾸지 않는다)
  - Recall(t)   = D-Fire Val(3,445장) 에서 conf ≥ t 인 TP 수 / GT 수. TP 는 eval_harness(md5 d5887b68) conf 0.10 캐시(dfire_val_c10)의 is_tp.
  - R_ref(det)  = 그 detector 의 A5000 baseline seed 0·3·4·5·6·7 의 Recall(0.25) 평균.
  - t_ref(run)  = Recall(t) ≥ R_ref 를 만족하는 가장 큰 t (= conf 내림차순 k 번째 TP 의 conf, k = ceil(R_ref·nGT)).
                  conf 0.10 까지 내려도 못 닿으면 reach=False, t_ref=0.10 으로 계산하고 표에 표시한다.
  - FAR(probe)  = 무화재 이미지 중 conf ≥ t_ref 인 검출이 1개 이상인 이미지 수 / 무화재 이미지 수.
  - 프로브: places365 exVolc(36,400; 주 지표) / FASDD val 무화재(파일명 neitherFireNorSmoke*, 3,995) / D-Fire Test 무화재(GT 없는 이미지, 2,005)
            / SkyFinder v2(30,511장 53 카메라; 카메라별 FAR 의 평균 + 전체 합산) / COCO 프로브 3,000(gprobe3000, 있으면).
  - 부 지표: conf 0.25 고정 FAR, t_ref 에서의 Fire·Smoke recall(Val), Test·FASDD recall, Test·FASDD 박스 FP.
  - 대비: detector×seed 블록(seed 3·4·5 × 2 detector = 6 블록)별 ln FAR 차이의 평균과 90% CI(t, df=블록 수−1). 비율 = exp(차이).
          판정 — CI 전체가 [1/1.15, 1.15] 안 → 동등 / CI 가 1 을 배제 → 차이 / 그 외 → 미결.  0 건은 (count+0.5)/(N+1).
산출(새 파일, --tag 로 구분): runs/analysis_43/far_runs_<tag>.csv, far_arms_<tag>.csv, far_contrasts_<tag>.csv, far_report_<tag>.txt
사용: python scripts/far_rescore.py --tag 261002 [--require places365_c10 fasdd_clean_val_remap_c10 dfire_test_c10]
문서 54 §B(10/9 사전 등록): --exclude-images <파일>(줄마다 Places365 image_file) 을 주면 그 이미지를 Places365 의 분모·분자·평가용 반쪽·장면 그룹에서
  모두 뺀다(수동 판정 실제 불·연기 이미지). t_ref 와 다른 프로브는 그대로. 옵션이 없으면 기존 동작과 같다."""
import argparse, glob, math, os, re, sys, time
import numpy as np, pandas as pd
from scipy import stats

ap = argparse.ArgumentParser(); ap.add_argument('--tag', default=time.strftime('%y%m%d')); ap.add_argument('--out', default='runs/analysis_43')
ap.add_argument('--require', nargs='*', default=['places365_c10', 'fasdd_clean_val_remap_c10', 'dfire_test_c10'])
ap.add_argument('--exclude-images', default=None, help='문서 54: Places365 에서 뺄 image_file 목록 파일'); A = ap.parse_args()
R = 'runs/detect/runs'; BASE_SEEDS = (0, 3, 4, 5, 6, 7); BLOCK_SEEDS = (3, 4, 5); MARGIN = math.log(1.15)
os.makedirs(A.out, exist_ok=True)
lines = []
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); lines.append(s)

# ---- 고정 메타 ----
cats = [l.split()[0][3:] for l in open('data/places365/meta/categories_places365.txt')]
p365 = {l.split()[0]: cats[int(l.split()[1])] for l in open('data/places365/meta/places365_val.txt')}
_SPL = 'runs/analysis_nh/p365_split_sel_eval.csv'
P365_EVALHALF = set(pd.read_csv(_SPL).query("half == 'eval'").image_file) if os.path.exists(_SPL) else set()
EXCL = set(l.strip() for l in open(A.exclude_images) if l.strip()) if A.exclude_images else set()
assert EXCL <= set(p365), f'--exclude-images 에 Places365 val 이 아닌 이름 {len(EXCL - set(p365))}개'
P365_EVALHALF -= EXCL
N_P365_ALL = len(p365) - len(EXCL); N_P365_EX = sum(c != 'volcano' for f, c in p365.items() if f not in EXCL)
WATER = set('waterfall fountain wave river lake/natural ocean hot_spring pond creek coast beach raft swimming_hole canal/natural lagoon marsh swamp dam watering_hole islet'.split())
SNOW = set('glacier iceberg ice_floe ice_shelf igloo snowfield ski_slope ski_resort mountain_snowy tundra crevasse ice_skating_rink/outdoor ice_skating_rink/indoor'.split())
def grp(c): return 'water' if c in WATER else 'snow_ice' if c in SNOW else 'volcano' if c == 'volcano' else 'other'
N_GRP = pd.Series([grp(c) for f, c in p365.items() if f not in EXCL]).value_counts().to_dict()
fas_val = [l.strip() for l in open(os.path.join(os.environ.get('FASDD_ROOT', 'data/FASDD'), 'annotations/YOLO_UAV/val.clean.txt')) if l.strip()]
N_FAS = sum(os.path.basename(p).startswith('neither') for p in fas_val)
def lbl_empty(p):
    lp = p.replace('/images/', '/labels/').rsplit('.', 1)[0] + '.txt'
    return (not os.path.exists(lp)) or not open(lp).read().strip()
dt_list = [l.strip() for l in open('data/lists/dfire_g2_test.txt') if l.strip()]
DT_NEG = set(os.path.basename(p) for p in dt_list if lbl_empty(p)); N_DT = len(DT_NEG)
sky = [l.strip() for l in open('data/lists/skyfinder_probe600v2.txt') if l.strip()]
SKY_N = pd.Series([os.path.basename(os.path.dirname(p)) for p in sky]).value_counts().to_dict()
gp = 'data/lists/probe_G_coco3000.txt'; N_GP = sum(1 for l in open(gp) if l.strip()) if os.path.exists(gp) else 0
if EXCL: P(f'# 문서 54 실제 불 제외: {A.exclude_images} {len(EXCL)}장 (exVolc 안 {sum(p365[f] != "volcano" for f in EXCL)}장)')
P(f'# far_rescore tag={A.tag} {time.strftime("%F %T")} | denominators: places365 exVolc {N_P365_EX} (all {N_P365_ALL}, groups {N_GRP}) | FASDD fire-free {N_FAS} | D-Fire Test fire-free {N_DT} | SkyFinder {len(sky)} imgs {len(SKY_N)} cams | COCO probe {N_GP}')

COLS = ['image_file', 'image_path', 'row_type', 'pred_conf', 'pred_cls', 'gt_cls', 'is_tp', 'is_fp', 'is_fn']
def rd(run, es, cols=COLS):
    f = f'{R}/{run}/eval/{es}/per_box.parquet'
    return pd.read_parquet(f, columns=cols) if os.path.exists(f) and os.path.exists(f'{R}/{run}/eval/{es}/summary.json') else None

def recall_set(df):
    """TP conf 배열(전체·클래스별)과 GT 수. class 0=smoke 1=fire (pred 기준; TP 는 같은 클래스 매칭)."""
    pr = df[df.row_type == 'pred']; tp = pr[pr.is_tp]; fn = df[df.is_fn]
    out = {}
    for k, c in (('all', None), ('smoke', 0), ('fire', 1)):
        t = tp if c is None else tp[tp.pred_cls.astype(float) == c]; f = fn if c is None else fn[fn.gt_cls.astype(float) == c]
        out[k] = (np.sort(t.pred_conf.values)[::-1], len(t) + len(f))
    return out, pr
def rec(rs, k, t): return float((rs[k][0] >= t).sum()) / max(1, rs[k][1])

runs = []
for d in sorted(glob.glob(f'{R}/*_a5k')):
    m = re.match(r'(waam|v8n|v8s)_dfireF1(.*)_s(\d+)_a5k$', os.path.basename(d))
    if m and os.path.exists(f'{d}/TRAIN_DONE'): runs.append((os.path.basename(d), m.group(1), m.group(2) or 'base', int(m.group(3))))
VAL = {}
for run, det, tag, seed in runs:
    v = rd(run, 'dfire_val_c10')
    if v is not None: VAL[run] = recall_set(v)[0]
RREF = {}
for det in ('waam', 'v8n', 'v8s'):
    bs = [s for s in BASE_SEEDS if f'{det}_dfireF1_s{s}_a5k' in VAL]   # v8s: 있는 baseline seed 전부(문서 53 시점 s3·4·5; 10/14 사전 등록: seed 6·7 추가 후 s3~7 — WAAM·v8n과 같은 규칙)
    if not bs: continue
    rr = [rec(VAL[f'{det}_dfireF1_s{s}_a5k'], 'all', 0.25) for s in bs]
    RREF[det] = float(np.mean(rr)); P(f'R_ref[{det}] = {RREF[det]:.4f}  (baseline s{tuple(bs)} Val recall@0.25: {[round(x, 4) for x in rr]}, nGT {VAL[f"{det}_dfireF1_s3_a5k"]["all"][1]})')

rows = []; grp_rows = []; skipped = []
for run, det, tag, seed in runs:
    if run not in VAL or any(rd(run, es, ['row_type']) is None for es in A.require): skipped.append(run); continue
    rs = VAL[run]; k = math.ceil(RREF[det] * rs['all'][1]); reach = k <= len(rs['all'][0]); t = float(rs['all'][0][k - 1]) if reach else 0.10
    row = dict(run=run, det=det, tag=tag, seed=seed, R_ref=RREF[det], t_ref=t, reach=reach, R_val_025=rec(rs, 'all', 0.25), R_val_t=rec(rs, 'all', t),
               R_val_fire_t=rec(rs, 'fire', t), R_val_smoke_t=rec(rs, 'smoke', t), R_val_fire_025=rec(rs, 'fire', 0.25), R_val_smoke_025=rec(rs, 'smoke', 0.25))
    # Places365
    p = rd(run, 'places365_c10'); pr = p[p.row_type == 'pred']
    if EXCL: pr = pr[~pr.image_file.isin(EXCL)]
    mx = pr.groupby('image_file').pred_conf.max(); cat = mx.index.map(p365.get); ex = cat != 'volcano'
    for nm, th in (('t', t), ('025', 0.25)):
        row[f'p365ex_alarm_{nm}'] = int(((mx >= th) & ex).sum()); row[f'p365ex_far_{nm}'] = row[f'p365ex_alarm_{nm}'] / N_P365_EX
        if P365_EVALHALF:
            ev = mx.index.isin(P365_EVALHALF); row[f'p365ev_alarm_{nm}'] = int(((mx >= th) & ex & ev).sum()); row[f'p365ev_far_{nm}'] = row[f'p365ev_alarm_{nm}'] / len(P365_EVALHALF)
    row['p365ex_boxFP_t'] = int(((pr.pred_conf >= t) & (pr.image_file.map(p365.get) != 'volcano')).sum())
    g = pd.Series(cat.map(grp))[(mx >= t).values].value_counts().to_dict()
    grp_rows.append(dict(run=run, det=det, tag=tag, seed=seed, **{f'alarm_{k2}': int(g.get(k2, 0)) for k2 in ('other', 'water', 'snow_ice', 'volcano')}))
    # FASDD val
    f = rd(run, 'fasdd_clean_val_remap_c10'); frs, fpr = recall_set(f); mx = fpr[fpr.image_file.str.startswith('neither')].groupby('image_file').pred_conf.max()
    for nm, th in (('t', t), ('025', 0.25)):
        row[f'fasdd_alarm_{nm}'] = int((mx >= th).sum()); row[f'fasdd_far_{nm}'] = row[f'fasdd_alarm_{nm}'] / N_FAS
    row.update(R_fasdd_t=rec(frs, 'all', t), R_fasdd_fire_t=rec(frs, 'fire', t), R_fasdd_smoke_t=rec(frs, 'smoke', t), fasdd_boxFP_t=int((fpr.is_fp & (fpr.pred_conf >= t)).sum()))
    # D-Fire Test
    d = rd(run, 'dfire_test_c10'); drs, dpr = recall_set(d); mx = dpr[dpr.image_file.isin(DT_NEG)].groupby('image_file').pred_conf.max()
    for nm, th in (('t', t), ('025', 0.25)):
        row[f'dtest_alarm_{nm}'] = int((mx >= th).sum()); row[f'dtest_far_{nm}'] = row[f'dtest_alarm_{nm}'] / N_DT
    row.update(R_test_t=rec(drs, 'all', t), R_test_fire_t=rec(drs, 'fire', t), R_test_smoke_t=rec(drs, 'smoke', t), dtest_boxFP_t=int((dpr.is_fp & (dpr.pred_conf >= t)).sum()))
    # SkyFinder v2 (카메라 평균 + 합산)
    s = rd(run, 'skyfinder600v2_c10', ['image_path', 'row_type', 'pred_conf'])
    if s is not None:
        sp = s[s.row_type == 'pred']; mx = sp.groupby('image_path').pred_conf.max(); cam = mx.index.map(lambda q: os.path.basename(os.path.dirname(q)))
        for nm, th in (('t', t), ('025', 0.25)):
            a = pd.Series(cam[(mx >= th).values]).value_counts().to_dict()
            row[f'sky_alarm_{nm}'] = int(sum(a.values())); row[f'sky_far_{nm}'] = row[f'sky_alarm_{nm}'] / len(sky); row[f'sky_camfar_{nm}'] = float(np.mean([a.get(c, 0) / n for c, n in SKY_N.items()]))
    # COCO 프로브
    c = rd(run, 'gprobe3000_c10', ['image_file', 'row_type', 'pred_conf'])
    if c is not None and N_GP:
        mx = c[c.row_type == 'pred'].groupby('image_file').pred_conf.max()
        for nm, th in (('t', t), ('025', 0.25)):
            row[f'coco_alarm_{nm}'] = int((mx >= th).sum()); row[f'coco_far_{nm}'] = row[f'coco_alarm_{nm}'] / N_GP
    rows.append(row)
D = pd.DataFrame(rows); D.to_csv(f'{A.out}/far_runs_{A.tag}.csv', index=False); pd.DataFrame(grp_rows).to_csv(f'{A.out}/far_p365_groups_{A.tag}.csv', index=False)
P(f'runs scored {len(D)} / {len(runs)} (캐시 미완 {len(skipped)}) | recall 미도달(reach=False) {int((~D.reach).sum())}: {D[~D.reach].run.tolist()}')

PROBES = [('p365ex', N_P365_EX), ('fasdd', N_FAS), ('dtest', N_DT), ('sky', len(sky)), ('coco', N_GP)]
def lf(r, pb, n, nm='t'):
    a = r.get(f'{pb}_alarm_{nm}'); return np.nan if a is None or pd.isna(a) else math.log((a + 0.5) / (n + 1)) if a == 0 else math.log(a / n)

# ---- arm 요약 ----
P('\n== arm × detector 평균 (t_ref 고정 recall; 괄호 = conf 0.25 고정) : FAR %')
arows = []
for (det, tag), g in D.groupby(['det', 'tag']):
    r = dict(det=det, tag=tag, n=len(g), seeds=' '.join(map(str, sorted(g.seed))), t_ref_mean=g.t_ref.mean(), R_val_fire_t=g.R_val_fire_t.mean(), R_val_smoke_t=g.R_val_smoke_t.mean(), R_test_t=g.R_test_t.mean(), R_fasdd_t=g.R_fasdd_t.mean())
    for pb, n in PROBES:
        for nm in ('t', '025'):
            if f'{pb}_far_{nm}' in g: r[f'{pb}_far_{nm}_pct'] = g[f'{pb}_far_{nm}'].mean() * 100
    arows.append(r)
AR = pd.DataFrame(arows); AR.to_csv(f'{A.out}/far_arms_{A.tag}.csv', index=False)
for r in arows:
    P(f"[{r['det']:4s}] {r['tag']:12s} n={r['n']} t {r['t_ref_mean']:.3f} | " + ' | '.join(f"{pb} {r[f'{pb}_far_t_pct']:.2f} ({r[f'{pb}_far_025_pct']:.2f})" for pb, _ in PROBES if f'{pb}_far_t_pct' in r and not pd.isna(r[f'{pb}_far_t_pct'])) + f" | R Val F/S {r['R_val_fire_t']:.3f}/{r['R_val_smoke_t']:.3f} Test {r['R_test_t']:.3f} FASDD {r['R_fasdd_t']:.3f}")

# ---- 대비 (블록 = detector×seed, seed 3·4·5) ----
CONTRASTS_W49 = [  # 문서 49 §B (10/6 등록, 결과 열람 전): 출처 교체 재현·최소 노출 문턱
    ('K14a O1000 − G1000', 'nOc1000', 'nGc1000', '등록'), ('K14b O1000 − Base', 'nOc1000', 'base', '등록'), ('K14c O100x10 − O1000', 'nOr100x10', 'nOc1000', '등록'),
    ('K14d O1000 − S1000', 'nOc1000', 'n3c1000', '등록'), ('K14e O100x10 − G100x10', 'nOr100x10', 'nGr100x10', '등록'),
    ('K15a G30x33 − G100x10', 'nGr30x33', 'nGr100x10', '등록'), ('K15b G30x33 − G10x100', 'nGr30x33', 'nGr10x100', '등록'), ('K15c G30x33 − Base', 'nGr30x33', 'base', '등록')]
CONTRASTS = [  # (이름, A tag, B tag, 등록 구분)
    ('S250 − Base', 'n3c250', 'base', '사후'), ('S500 − Base', 'n3c500', 'base', '사후'), ('S1000 − Base', 'n3c1000', 'base', '사후'), ('S2000 − Base', 'n3c2000', 'base', '사후'), ('S3600 − Base', 'n3c3600', 'base', '사후'),
    ('S3600 − S2000', 'n3c3600', 'n3c2000', '사후'), ('HARD − RAND(S1000)', 'n3H1000', 'n3c1000', '사후'), ('EASY − RAND(S1000)', 'n3E1000', 'n3c1000', '사후'), ('HS − HARD', 'n3HS1000', 'n3H1000', '사후'),
    ('3600smk − S3600', 'n3c3600smk', 'n3c3600', '사후'), ('3600fir − S3600', 'n3c3600fir', 'n3c3600', '사후'), ('1000smk − S1000', 'n3c1000smk', 'n3c1000', '사후'), ('1000fir − S1000', 'n3c1000fir', 'n3c1000', '사후'),
    ('K1  DUP1000 − Base', 'ndup1000', 'base', '등록'), ('K1b G1000 − DUP1000', 'nGc1000', 'ndup1000', '등록'), ('K2  G1000 − S1000', 'nGc1000', 'n3c1000', '등록'), ('K3  G100x10 − G1000', 'nGr100x10', 'nGc1000', '등록'),
    ('K4a G3600 − S3600', 'nGc3600', 'n3c3600', '등록'), ('K4b G3600 − G1000', 'nGc3600', 'nGc1000', '등록'), ('K4c G10000 − G3600', 'nGc10000', 'nGc3600', '등록'),
    ('G1000 − Base', 'nGc1000', 'base', '등록'), ('G3600 − Base', 'nGc3600', 'base', '등록'), ('G10000 − Base', 'nGc10000', 'base', '등록'), ('G100x10 − Base', 'nGr100x10', 'base', '등록'),
    # 문서 44 §B 2차 wave 등록 대비(10/4, 결과 열람 전)
    ('K10a G250 − Base', 'nGc250', 'base', '등록'), ('K10b G500 − Base', 'nGc500', 'base', '등록'), ('K10c G500 − G250', 'nGc500', 'nGc250', '등록'), ('K10d G1000 − G500', 'nGc1000', 'nGc500', '등록'),
    ('K10e G250 − S250', 'nGc250', 'n3c250', '등록'), ('K10f G500 − S500', 'nGc500', 'n3c500', '등록'),
    ('K11a G10x100 − G100x10', 'nGr10x100', 'nGr100x10', '등록'), ('K11b G10x100 − G1000', 'nGr10x100', 'nGc1000', '등록'), ('K11c G10x100 − Base', 'nGr10x100', 'base', '등록'),
    ('K12a S+G7200 − G3600', 'n3cG3600', 'nGc3600', '등록'), ('K12b S+G7200 − S3600', 'n3cG3600', 'n3c3600', '등록'), ('K12c S+G7200 − G10000', 'n3cG3600', 'nGc10000', '참고')]
IDX = {(r.det, r.tag, r.seed): r for r in D.itertuples()}
def contrast(a, b, pb, n, dets=('waam', 'v8n'), seeds=BLOCK_SEEDS, nm='t'):
    d = []
    for det in dets:
        for s in seeds:
            ra, rb = IDX.get((det, a, s)), IDX.get((det, b, s))
            if ra is None or rb is None: continue
            x, y = lf(ra._asdict(), pb, n, nm), lf(rb._asdict(), pb, n, nm)
            if not (np.isnan(x) or np.isnan(y)): d.append(x - y)
    if len(d) < 2: return None
    d = np.array(d); m = d.mean(); se = d.std(ddof=1) / math.sqrt(len(d)); h = stats.t.ppf(0.95, len(d) - 1) * se; lo, hi = m - h, m + h
    v = '동등' if (lo >= -MARGIN and hi <= MARGIN) else '차이' if (lo > 0 or hi < 0) else '미결'
    return dict(n_blocks=len(d), ratio=math.exp(m), pct=(math.exp(m) - 1) * 100, ci_lo_pct=(math.exp(lo) - 1) * 100, ci_hi_pct=(math.exp(hi) - 1) * 100, verdict=v, n_neg=int((d < 0).sum()), by_block=' '.join(f'{(math.exp(x)-1)*100:+.0f}' for x in d))
crow = []
P('\n== 대비: FAR 비율 변화 %, 90% CI, 판정 (주 지표 = places365 exVolc @ t_ref; 나머지 프로브는 방향 확인)')
for name, a, b, reg in CONTRASTS + CONTRASTS_W49:
    c0 = contrast(a, b, 'p365ex', N_P365_EX)
    if c0 is None: P(f'[{reg}] {name:22s}: 대기(run 없음)'); continue
    s = f"[{reg}] {name:22s}: {c0['pct']:+6.1f}% [{c0['ci_lo_pct']:+.1f}, {c0['ci_hi_pct']:+.1f}] {c0['verdict']} (블록 {c0['n_blocks']}, 감소 {c0['n_neg']}/{c0['n_blocks']}; {c0['by_block']})"
    conf = []
    for pb, n in PROBES[1:]:
        c = contrast(a, b, pb, n)
        if c: conf.append(f"{pb} {c['pct']:+.0f}% ({c['n_neg']}/{c['n_blocks']})"); crow.append(dict(contrast=name, reg=reg, probe=pb, scope='pooled', op='t_ref', **c))
    P(s + ' || ' + ' · '.join(conf))
    crow.append(dict(contrast=name, reg=reg, probe='p365ex', scope='pooled', op='t_ref', **c0))
    for det in ('waam', 'v8n'):
        c = contrast(a, b, 'p365ex', N_P365_EX, dets=(det,))
        if c: crow.append(dict(contrast=name, reg=reg, probe='p365ex', scope=det, op='t_ref', **c))
    c = contrast(a, b, 'p365ex', N_P365_EX, nm='025')
    if c: crow.append(dict(contrast=name, reg=reg, probe='p365ex', scope='pooled', op='conf0.25', **c))
# ---- 5 seed 대비 (문서 43 §D-6 개정 10/3: K2·K3 arm 에 seed 6·7 추가 → 최종 판정은 seed 3·4·5·6·7 블록 10개) ----
SEEDS5 = (3, 4, 5, 6, 7)
CONTRASTS5_W51 = [  # 문서 51 §B (10/7 등록, 결과 열람 전): 선별 hard × 다양성 2×2, 블록 = det × seed 3~7
    ('K16a CL-HARD − CL-RAND [5 seed]', 'nCLH1000', 'nCLR1000', '등록'), ('K16b CL-RAND − G1000 [5 seed]', 'nCLR1000', 'nGc1000', '등록'),
    ('K16c G-HARD − G1000 [5 seed]', 'nGH1000', 'nGc1000', '등록'), ('K16d CL-HARD − G1000 [5 seed]', 'nCLH1000', 'nGc1000', '등록'),
    ('K16e G-HARD − CL-HARD [5 seed]', 'nGH1000', 'nCLH1000', '등록'), ('CL-RAND − Base [5 seed, 참고]', 'nCLR1000', 'base', '참고'),
    ('CL-HARD − Base [5 seed, 참고]', 'nCLH1000', 'base', '참고'), ('G-HARD − Base [5 seed, 참고]', 'nGH1000', 'base', '참고')]
CONTRASTS5 = [('K2  G1000 − S1000 [5 seed]', 'nGc1000', 'n3c1000', '등록'), ('K3  G100x10 − G1000 [5 seed]', 'nGr100x10', 'nGc1000', '등록'),
              ('G1000 − Base [5 seed, 참고]', 'nGc1000', 'base', '참고'), ('S1000 − Base [5 seed, 참고]', 'n3c1000', 'base', '참고'),
              ('G100x10 − Base [5 seed, 참고]', 'nGr100x10', 'base', '참고'), ('G100x10 − S1000 [5 seed, 참고]', 'nGr100x10', 'n3c1000', '참고')]
P('\n== 5 seed 대비 (블록 = detector × seed 3·4·5·6·7, 최대 10)')
for name, a, b, reg in CONTRASTS5 + CONTRASTS5_W51:
    c0 = contrast(a, b, 'p365ex', N_P365_EX, seeds=SEEDS5)
    if c0 is None or c0['n_blocks'] < 10: P(f'[{reg}] {name:30s}: 대기(블록 {0 if c0 is None else c0["n_blocks"]}/10)'); continue
    conf = []
    for pb, n in PROBES[1:]:
        c = contrast(a, b, pb, n, seeds=SEEDS5)
        if c: conf.append(f"{pb} {c['pct']:+.0f}% ({c['n_neg']}/{c['n_blocks']})"); crow.append(dict(contrast=name, reg=reg, probe=pb, scope='pooled5', op='t_ref', **c))
    P(f"[{reg}] {name:30s}: {c0['pct']:+6.1f}% [{c0['ci_lo_pct']:+.1f}, {c0['ci_hi_pct']:+.1f}] {c0['verdict']} (블록 {c0['n_blocks']}, 감소 {c0['n_neg']}/{c0['n_blocks']}; {c0['by_block']}) || " + ' · '.join(conf))
    crow.append(dict(contrast=name, reg=reg, probe='p365ex', scope='pooled5', op='t_ref', **c0))
    for det in ('waam', 'v8n'):
        c = contrast(a, b, 'p365ex', N_P365_EX, dets=(det,), seeds=SEEDS5)
        if c: crow.append(dict(contrast=name, reg=reg, probe='p365ex', scope=det + '5', op='t_ref', **c)); P(f'      [{det}] {c["pct"]:+.1f}% [{c["ci_lo_pct"]:+.1f}, {c["ci_hi_pct"]:+.1f}] {c["verdict"]} ({c["n_neg"]}/{c["n_blocks"]})')
# ---- 문서 48 §C-3: NH1000 (블록 = detector × seed 3·4·5·6·7; 주 지표 = Places365 평가용 반쪽 18,200장) ----
if P365_EVALHALF:
    NEV = len(P365_EVALHALF)
    P(f'\n== 문서 48 K13 (주 지표 = Places365 평가용 반쪽 {NEV}장, 블록 detector × seed 3~7)')
    for name, a, b in (('K13a NH1000 − G1000', 'nNH1000', 'nGc1000'), ('K13b NH1000 − Base', 'nNH1000', 'base'), ('K13c NH1000 − S1000', 'nNH1000', 'n3c1000')):
        c0 = contrast(a, b, 'p365ev', NEV, seeds=SEEDS5)
        if c0 is None: P(f'[등록] {name:22s}: 대기'); continue
        conf = []
        for pb, n in [('p365ex', N_P365_EX)] + PROBES[1:4]:
            c = contrast(a, b, pb, n, seeds=SEEDS5)
            if c: conf.append(f"{pb} {c['pct']:+.0f}% ({c['n_neg']}/{c['n_blocks']})"); crow.append(dict(contrast=name, reg='등록', probe=pb, scope='pooled5', op='t_ref', **c))
        P(f"[등록] {name:22s}: {c0['pct']:+6.1f}% [{c0['ci_lo_pct']:+.1f}, {c0['ci_hi_pct']:+.1f}] {c0['verdict']} (블록 {c0['n_blocks']}, 감소 {c0['n_neg']}/{c0['n_blocks']}; {c0['by_block']}) || " + ' · '.join(conf))
        crow.append(dict(contrast=name, reg='등록', probe='p365ev', scope='pooled5', op='t_ref', **c0))
        for det in ('waam', 'v8n'):
            c = contrast(a, b, 'p365ev', NEV, dets=(det,), seeds=SEEDS5)
            if c: crow.append(dict(contrast=name, reg='등록', probe='p365ev', scope=det + '5', op='t_ref', **c)); P(f'      [{det}] {c["pct"]:+.1f}% [{c["ci_lo_pct"]:+.1f}, {c["ci_hi_pct"]:+.1f}] {c["verdict"]} ({c["n_neg"]}/{c["n_blocks"]})')
pd.DataFrame(crow).to_csv(f'{A.out}/far_contrasts_{A.tag}.csv', index=False)

# ---- 문서 53 (10/8 등록): YOLOv8s detector 일반화, 블록 = v8s × seed 3·4·5 ----
if 'v8s' in RREF:
    P('\n== 문서 53 K17 (YOLOv8s, 블록 3 = seed 3·4·5; 주 지표 Places365 exVolc 전체)')
    for name, a, b in (('K17a v8s G1000 − Base', 'nGc1000', 'base'), ('K17b v8s G3600 − Base', 'nGc3600', 'base'), ('K17c v8s G3600 − G1000', 'nGc3600', 'nGc1000')):
        c0 = contrast(a, b, 'p365ex', N_P365_EX, dets=('v8s',))
        if c0 is None: P(f'[등록] {name:24s}: 대기'); continue
        conf = []
        for pb, n in PROBES[1:4]:
            c = contrast(a, b, pb, n, dets=('v8s',))
            if c: conf.append(f"{pb} {c['pct']:+.0f}% ({c['n_neg']}/{c['n_blocks']})"); crow.append(dict(contrast=name, reg='등록', probe=pb, scope='v8s', op='t_ref', **c))
        P(f"[등록] {name:24s}: {c0['pct']:+6.1f}% [{c0['ci_lo_pct']:+.1f}, {c0['ci_hi_pct']:+.1f}] {c0['verdict']} (블록 {c0['n_blocks']}, 감소 {c0['n_neg']}/{c0['n_blocks']}; {c0['by_block']}) || " + ' · '.join(conf))
        crow.append(dict(contrast=name, reg='등록', probe='p365ex', scope='v8s', op='t_ref', **c0))
        for det in ('waam', 'v8n'):
            c = contrast(a, b, 'p365ex', N_P365_EX, dets=(det,))
            if c: P(f'      (참고 같은 대비 {det} s3·4·5) {c["pct"]:+.1f}% [{c["ci_lo_pct"]:+.1f}, {c["ci_hi_pct"]:+.1f}]')
    # ---- 10/14 사전 등록(사용자 결정 "추천 1", 결과 열람 전; 문서 58 예정): v8s seed 6·7 추가(a5k_v8s_k17c.sh) 후 K17 최종 판정 = v8s × seed 3~7 블록 5.
    #      R_ref(v8s) 는 위 규칙대로 s3~7 평균이 되므로 3 seed 행(scope v8s)도 함께 움직인다 — 그 행은 참고로만 남긴다. seed 6·7 run 이 없으면 이 블록은 아무것도 내지 않는다(기존 출력 불변).
    if any(('v8s', 'base', s) in IDX for s in (6, 7)):
        P('\n== K17 [5 seed] (YOLOv8s, 블록 = seed 3·4·5·6·7, 최대 5; 10/14 사전 등록 — 최종 판정)')
        for name, a, b in (('K17a v8s G1000 − Base [5 seed]', 'nGc1000', 'base'), ('K17b v8s G3600 − Base [5 seed]', 'nGc3600', 'base'), ('K17c v8s G3600 − G1000 [5 seed]', 'nGc3600', 'nGc1000')):
            c0 = contrast(a, b, 'p365ex', N_P365_EX, dets=('v8s',), seeds=SEEDS5)
            if c0 is None or c0['n_blocks'] < 5: P(f'[등록] {name:33s}: 대기(블록 {0 if c0 is None else c0["n_blocks"]}/5)'); continue
            conf = []
            for pb, n in PROBES[1:4]:
                c = contrast(a, b, pb, n, dets=('v8s',), seeds=SEEDS5)
                if c: conf.append(f"{pb} {c['pct']:+.0f}% ({c['n_neg']}/{c['n_blocks']})"); crow.append(dict(contrast=name, reg='등록', probe=pb, scope='v8s5', op='t_ref', **c))
            P(f"[등록] {name:33s}: {c0['pct']:+6.1f}% [{c0['ci_lo_pct']:+.1f}, {c0['ci_hi_pct']:+.1f}] {c0['verdict']} (블록 {c0['n_blocks']}, 감소 {c0['n_neg']}/{c0['n_blocks']}; {c0['by_block']}) || " + ' · '.join(conf))
            crow.append(dict(contrast=name, reg='등록', probe='p365ex', scope='v8s5', op='t_ref', **c0))
            c = contrast(a, b, 'p365ex', N_P365_EX, dets=('v8s',), seeds=SEEDS5, nm='025')
            if c: crow.append(dict(contrast=name, reg='등록', probe='p365ex', scope='v8s5', op='conf0.25', **c))
    pd.DataFrame(crow).to_csv(f'{A.out}/far_contrasts_{A.tag}.csv', index=False)

# ---- 10/15 사전 등록(wave cap5, scripts/a5k_cap5.sh 헤더; 계획변경 문서 60 예정): 일반 풀 용량 곡선 [5 seed](블록 = det × seed 3~7 = 10) + 포화점 정의.
#      cap5 run(nGc2000, 또는 nGc250·500·3600·10000 의 seed 6·7)이 하나도 없으면 아무것도 내지 않는다(기존 출력 불변 — 회귀 _regress_261015 로 확인).
#      (a) G{250..10000} − Base, 인접 단계 차(=K10c·K10d·K4b·K4c 의 [5 seed] 판) (b) 포화점 = X − G10000 (X ∈ {2000, 3600}) 이 "동등"인 가장 작은 X
#      (c) 기술 통계(판정 아님): 구간별 d ln(FAR)/d ln(N). 규칙·동등 한계·R_ref 는 위와 동일. 3 seed 행(K10·K4)은 참고 병기.
_CAP5_NEW67 = ("nGc250", "nGc500", "nGc3600", "nGc10000")
if any((det, "nGc2000", s) in IDX for det in ("waam", "v8n") for s in SEEDS5) or any((det, t, s) in IDX for det in ("waam", "v8n") for t in _CAP5_NEW67 for s in (6, 7)):
    CONTRASTS_CAP5 = [("Cb250 G250 − Base [5 seed]", "nGc250", "base", "등록"), ("Cb500 G500 − Base [5 seed]", "nGc500", "base", "등록"), ("Cb1000 G1000 − Base [5 seed]", "nGc1000", "base", "등록"),
                      ("Cb2000 G2000 − Base [5 seed]", "nGc2000", "base", "등록"), ("Cb3600 G3600 − Base [5 seed]", "nGc3600", "base", "등록"), ("Cb10000 G10000 − Base [5 seed]", "nGc10000", "base", "등록"),
                      ("Cs500 G500 − G250 [5 seed]", "nGc500", "nGc250", "등록"), ("Cs1000 G1000 − G500 [5 seed]", "nGc1000", "nGc500", "등록"), ("Cs2000 G2000 − G1000 [5 seed]", "nGc2000", "nGc1000", "등록"),
                      ("Cs3600 G3600 − G2000 [5 seed]", "nGc3600", "nGc2000", "등록"), ("Cs10000 G10000 − G3600 [5 seed] (=K4c)", "nGc10000", "nGc3600", "등록"),
                      ("Csat2000 G2000 − G10000 [5 seed]", "nGc2000", "nGc10000", "등록"), ("Csat3600 G3600 − G10000 [5 seed]", "nGc3600", "nGc10000", "등록"),
                      ("C G2000 − S2000 [3 seed, 참고]", "nGc2000", "n3c2000", "참고")]
    P("\n== cap5 용량 곡선 [5 seed] (블록 = detector × seed 3~7, 최대 10; 10/15 사전 등록 — 포화점 = X − G10000 이 동등인 가장 작은 X)")
    for name, a, b, reg in CONTRASTS_CAP5:
        five = "3 seed" not in name; seeds = SEEDS5 if five else BLOCK_SEEDS; need = 10 if five else 6; sc = "pooled5" if five else "pooled"
        c0 = contrast(a, b, "p365ex", N_P365_EX, seeds=seeds)
        if c0 is None or c0["n_blocks"] < need: P(f"[{reg}] {name:38s}: 대기(블록 {0 if c0 is None else c0['n_blocks']}/{need})"); continue
        conf = []
        for pb, n in PROBES[1:4]:
            c = contrast(a, b, pb, n, seeds=seeds)
            if c: conf.append(f"{pb} {c['pct']:+.0f}% ({c['n_neg']}/{c['n_blocks']})"); crow.append(dict(contrast=name, reg=reg, probe=pb, scope=sc, op="t_ref", **c))
        P(f"[{reg}] {name:38s}: {c0['pct']:+6.1f}% [{c0['ci_lo_pct']:+.1f}, {c0['ci_hi_pct']:+.1f}] {c0['verdict']} (블록 {c0['n_blocks']}, 감소 {c0['n_neg']}/{c0['n_blocks']}; {c0['by_block']}) || " + " · ".join(conf))
        crow.append(dict(contrast=name, reg=reg, probe="p365ex", scope=sc, op="t_ref", **c0))
        for det in ("waam", "v8n"):
            c = contrast(a, b, "p365ex", N_P365_EX, dets=(det,), seeds=seeds)
            if c: crow.append(dict(contrast=name, reg=reg, probe="p365ex", scope=det + ("5" if five else ""), op="t_ref", **c)); P(f"      [{det}] {c['pct']:+.1f}% [{c['ci_lo_pct']:+.1f}, {c['ci_hi_pct']:+.1f}] {c['verdict']} ({c['n_neg']}/{c['n_blocks']})")
        c = contrast(a, b, "p365ex", N_P365_EX, seeds=seeds, nm="025")
        if c: crow.append(dict(contrast=name, reg=reg, probe="p365ex", scope=sc, op="conf0.25", **c))
    NS = [250, 500, 1000, 2000, 3600, 10000]
    P("== cap5 기술 통계: 구간별 d ln(FAR) / d ln(N) (블록 평균 ± sd, 블록 수) — 판정에 쓰지 않음")
    for i in range(len(NS) - 1):
        a, b = f"nGc{NS[i+1]}", f"nGc{NS[i]}"; sl = []
        for det in ("waam", "v8n"):
            for s in SEEDS5:
                ra, rb = IDX.get((det, a, s)), IDX.get((det, b, s))
                if ra is None or rb is None: continue
                x, y = lf(ra._asdict(), "p365ex", N_P365_EX), lf(rb._asdict(), "p365ex", N_P365_EX)
                if not (np.isnan(x) or np.isnan(y)): sl.append((x - y) / math.log(NS[i+1] / NS[i]))
        if sl: P(f"   {NS[i]:>5d}→{NS[i+1]:<5d}: {np.mean(sl):+.3f} ± {(np.std(sl, ddof=1) if len(sl) > 1 else 0):.3f} (블록 {len(sl)})")
    pd.DataFrame(crow).to_csv(f"{A.out}/far_contrasts_{A.tag}.csv", index=False)

# ---- 10/16 사전 등록(wave 2, scripts/a5k_wave2.sh 헤더; 문서 64 §4-3 사용자 결정): 촘촘한 사다리 100·300·5,000·7,000 (seed 3·4·5, 블록 6).
#      wave2 run(nGc100·300·5000·7000)이 하나도 없으면 아무것도 내지 않는다(기존 출력 불변 — 회귀 _regress_261017 로 확인).
#      (a) G{100,300,5000,7000} − Base; 단계 차 300−100, 500−300, 5000−3600, 7000−5000, 10000−7000 (b) 포화점 재판정 X − G10000 (X ∈ {3600, 5000, 7000}, 블록 6)
#      (c) 참고: G100x10 − G100 [3 seed] (같은 100장 반복 10회 vs 1회) (d) 기술 통계: 10점 구간 기울기. 판정 = 주 지표(원래 FAR), FAR_A(--exclude-images)는 강건성 표기.
_WAVE2 = ("nGc100", "nGc300", "nGc5000", "nGc7000")
if any((det, t, s) in IDX for det in ("waam", "v8n") for t in _WAVE2 for s in BLOCK_SEEDS):
    CONTRASTS_W2 = [("W100 G100 − Base [3 seed]", "nGc100", "base", "등록"), ("W300 G300 − Base [3 seed]", "nGc300", "base", "등록"),
                    ("W5000 G5000 − Base [3 seed]", "nGc5000", "base", "등록"), ("W7000 G7000 − Base [3 seed]", "nGc7000", "base", "등록"),
                    ("Ws300 G300 − G100 [3 seed]", "nGc300", "nGc100", "등록"), ("Ws500 G500 − G300 [3 seed]", "nGc500", "nGc300", "등록"),
                    ("Ws5000 G5000 − G3600 [3 seed]", "nGc5000", "nGc3600", "등록"), ("Ws7000 G7000 − G5000 [3 seed]", "nGc7000", "nGc5000", "등록"), ("Ws10000 G10000 − G7000 [3 seed]", "nGc10000", "nGc7000", "등록"),
                    ("Wsat3600 G3600 − G10000 [3 seed]", "nGc3600", "nGc10000", "등록"), ("Wsat5000 G5000 − G10000 [3 seed]", "nGc5000", "nGc10000", "등록"), ("Wsat7000 G7000 − G10000 [3 seed]", "nGc7000", "nGc10000", "등록"),
                    ("W100x10 G100x10 − G100 [3 seed, 참고]", "nGr100x10", "nGc100", "참고")]
    P("\n== wave2 촘촘한 사다리 [3 seed] (블록 = detector × seed 3·4·5 = 6; 10/16 사전 등록 — 포화점 재판정 = X − G10000 (X ∈ {3600, 5000, 7000}) 이 동등인 가장 작은 X; 판정 = 주 지표)")
    for name, a, b, reg in CONTRASTS_W2:
        c0 = contrast(a, b, "p365ex", N_P365_EX)
        if c0 is None or c0["n_blocks"] < 6: P(f"[{reg}] {name:38s}: 대기(블록 {0 if c0 is None else c0['n_blocks']}/6)"); continue
        conf = []
        for pb, n in PROBES[1:4]:
            c = contrast(a, b, pb, n)
            if c: conf.append(f"{pb} {c['pct']:+.0f}% ({c['n_neg']}/{c['n_blocks']})"); crow.append(dict(contrast=name, reg=reg, probe=pb, scope="pooled", op="t_ref", **c))
        P(f"[{reg}] {name:38s}: {c0['pct']:+6.1f}% [{c0['ci_lo_pct']:+.1f}, {c0['ci_hi_pct']:+.1f}] {c0['verdict']} (블록 {c0['n_blocks']}, 감소 {c0['n_neg']}/{c0['n_blocks']}; {c0['by_block']}) || " + " · ".join(conf))
        crow.append(dict(contrast=name, reg=reg, probe="p365ex", scope="pooled", op="t_ref", **c0))
        for det in ("waam", "v8n"):
            c = contrast(a, b, "p365ex", N_P365_EX, dets=(det,))
            if c: crow.append(dict(contrast=name, reg=reg, probe="p365ex", scope=det, op="t_ref", **c)); P(f"      [{det}] {c['pct']:+.1f}% [{c['ci_lo_pct']:+.1f}, {c['ci_hi_pct']:+.1f}] {c['verdict']} ({c['n_neg']}/{c['n_blocks']})")
        c = contrast(a, b, "p365ex", N_P365_EX, nm="025")
        if c: crow.append(dict(contrast=name, reg=reg, probe="p365ex", scope="pooled", op="conf0.25", **c))
    NS10 = [100, 250, 300, 500, 1000, 2000, 3600, 5000, 7000, 10000]
    P("== wave2 기술 통계: 10점 구간별 d ln(FAR) / d ln(N) (seed 3·4·5 블록 평균 ± sd, 블록 수) — 판정에 쓰지 않음")
    for i in range(len(NS10) - 1):
        a, b = f"nGc{NS10[i+1]}", f"nGc{NS10[i]}"; sl = []
        for det in ("waam", "v8n"):
            for s in BLOCK_SEEDS:
                ra, rb = IDX.get((det, a, s)), IDX.get((det, b, s))
                if ra is None or rb is None: continue
                x, y = lf(ra._asdict(), "p365ex", N_P365_EX), lf(rb._asdict(), "p365ex", N_P365_EX)
                if not (np.isnan(x) or np.isnan(y)): sl.append((x - y) / math.log(NS10[i+1] / NS10[i]))
        if sl: P(f"   {NS10[i]:>5d}→{NS10[i+1]:<5d}: {np.mean(sl):+.3f} ± {(np.std(sl, ddof=1) if len(sl) > 1 else 0):.3f} (블록 {len(sl)})")
    pd.DataFrame(crow).to_csv(f"{A.out}/far_contrasts_{A.tag}.csv", index=False)

# ---- 10/18 사전 등록(sat5, scripts/a5k_sat5.sh 헤더; 문서 69 사용자 결정 1번): 포화점 재판정 [5 seed] (블록 = detector × seed 3~7 = 10).
#      sat5 run(nGc5000·nGc7000 의 seed 6·7)이 하나도 없으면 아무것도 내지 않는다(기존 출력 불변 — 회귀 _regress_261018 로 확인).
#      (a) G5000 − Base, G7000 − Base; 단계 차 5000−3600, 7000−5000, 10000−7000 (b) 포화점 재판정 X − G10000 (X ∈ {3600, 5000, 7000}; 3600 = cap5 Csat3600 과 같은 값)
#      판정 = 각 대비의 약한 쪽(원래 FAR vs FAR_A, 문서 54 B-4)은 결과 문서에서 두 tag 를 맞대어 적용. 기술 통계: 3600→5000→7000→10000 구간 기울기 [5 seed].
if any((det, t, s) in IDX for det in ("waam", "v8n") for t in ("nGc5000", "nGc7000") for s in (6, 7)):
    CONTRASTS_S5 = [("S5b5000 G5000 − Base [5 seed]", "nGc5000", "base"), ("S5b7000 G7000 − Base [5 seed]", "nGc7000", "base"),
                    ("S5s5000 G5000 − G3600 [5 seed]", "nGc5000", "nGc3600"), ("S5s7000 G7000 − G5000 [5 seed]", "nGc7000", "nGc5000"), ("S5s10000 G10000 − G7000 [5 seed]", "nGc10000", "nGc7000"),
                    ("S5sat3600 G3600 − G10000 [5 seed]", "nGc3600", "nGc10000"), ("S5sat5000 G5000 − G10000 [5 seed]", "nGc5000", "nGc10000"), ("S5sat7000 G7000 − G10000 [5 seed]", "nGc7000", "nGc10000")]
    P("\n== sat5 포화점 재판정 [5 seed] (블록 = detector × seed 3~7 = 10; 10/18 사전 등록 문서 69 — 포화점 = X − G10000 (X ∈ {3600, 5000, 7000}) 판정으로 4경우 + 그 밖)")
    for name, a, b in CONTRASTS_S5:
        c0 = contrast(a, b, "p365ex", N_P365_EX, seeds=SEEDS5)
        if c0 is None or c0["n_blocks"] < 10: P(f"[등록] {name:38s}: 대기(블록 {0 if c0 is None else c0['n_blocks']}/10)"); continue
        conf = []
        for pb, n in PROBES[1:4]:
            c = contrast(a, b, pb, n, seeds=SEEDS5)
            if c: conf.append(f"{pb} {c['pct']:+.0f}% ({c['n_neg']}/{c['n_blocks']})"); crow.append(dict(contrast=name, reg="등록", probe=pb, scope="pooled5", op="t_ref", **c))
        P(f"[등록] {name:38s}: {c0['pct']:+6.1f}% [{c0['ci_lo_pct']:+.1f}, {c0['ci_hi_pct']:+.1f}] {c0['verdict']} (블록 {c0['n_blocks']}, 감소 {c0['n_neg']}/{c0['n_blocks']}; {c0['by_block']}) || " + " · ".join(conf))
        crow.append(dict(contrast=name, reg="등록", probe="p365ex", scope="pooled5", op="t_ref", **c0))
        for det in ("waam", "v8n"):
            c = contrast(a, b, "p365ex", N_P365_EX, dets=(det,), seeds=SEEDS5)
            if c: crow.append(dict(contrast=name, reg="등록", probe="p365ex", scope=det + "5", op="t_ref", **c)); P(f"      [{det}] {c['pct']:+.1f}% [{c['ci_lo_pct']:+.1f}, {c['ci_hi_pct']:+.1f}] {c['verdict']} ({c['n_neg']}/{c['n_blocks']})")
        c = contrast(a, b, "p365ex", N_P365_EX, nm="025", seeds=SEEDS5)
        if c: crow.append(dict(contrast=name, reg="등록", probe="p365ex", scope="pooled5", op="conf0.25", **c))
    NS4 = [3600, 5000, 7000, 10000]
    P("== sat5 기술 통계: 구간별 d ln(FAR) / d ln(N) [5 seed] (블록 평균 ± sd, 블록 수) — 판정에 쓰지 않음")
    for i in range(len(NS4) - 1):
        a, b = f"nGc{NS4[i+1]}", f"nGc{NS4[i]}"; sl = []
        for det in ("waam", "v8n"):
            for s in SEEDS5:
                ra, rb = IDX.get((det, a, s)), IDX.get((det, b, s))
                if ra is None or rb is None: continue
                x, y = lf(ra._asdict(), "p365ex", N_P365_EX), lf(rb._asdict(), "p365ex", N_P365_EX)
                if not (np.isnan(x) or np.isnan(y)): sl.append((x - y) / math.log(NS4[i+1] / NS4[i]))
        if sl: P(f"   {NS4[i]:>5d}→{NS4[i+1]:<5d}: {np.mean(sl):+.3f} ± {(np.std(sl, ddof=1) if len(sl) > 1 else 0):.3f} (블록 {len(sl)})")
    pd.DataFrame(crow).to_csv(f"{A.out}/far_contrasts_{A.tag}.csv", index=False)

# ---- 10/18 사전 등록(hn5, scripts/a5k_hn5.sh 헤더; 문서 70): HN(S) 사다리 [5 seed] (블록 = detector × seed 3~7 = 10).
#      hn5 run(n3c250·500·2000 의 seed 6·7)이 하나도 없으면 아무것도 내지 않는다(기존 출력 불변 — 회귀 _regress_261018b 로 확인).
#      (a) S{250,500,1000,2000,3600} − Base (b) 단계 차 500−250, 1000−500, 2000−1000, 3600−2000 (c) G{N} − S{N}. HN 포화 문장 = S3600 − S2000 판정(약한 쪽은 결과 문서에서 두 tag 맞대어 적용).
if any((det, t, s) in IDX for det in ("waam", "v8n") for t in ("n3c250", "n3c500", "n3c2000") for s in (6, 7)):
    _NS = (250, 500, 1000, 2000, 3600)
    CONTRASTS_H5 = [(f"H5b{n} S{n} − Base [5 seed]", f"n3c{n}", "base") for n in _NS]
    CONTRASTS_H5 += [(f"H5s{_NS[i+1]} S{_NS[i+1]} − S{_NS[i]} [5 seed]", f"n3c{_NS[i+1]}", f"n3c{_NS[i]}") for i in range(len(_NS) - 1)]
    CONTRASTS_H5 += [(f"H5g{n} G{n} − S{n} [5 seed]", f"nGc{n}", f"n3c{n}") for n in _NS]
    P("\n== hn5 HN(S) 사다리 [5 seed] (블록 = detector × seed 3~7 = 10; 10/18 사전 등록 문서 70 — HN 포화 문장 = S3600 − S2000)")
    for name, a, b in CONTRASTS_H5:
        c0 = contrast(a, b, "p365ex", N_P365_EX, seeds=SEEDS5)
        if c0 is None or c0["n_blocks"] < 10: P(f"[등록] {name:38s}: 대기(블록 {0 if c0 is None else c0['n_blocks']}/10)"); continue
        conf = []
        for pb, n in PROBES[1:4]:
            c = contrast(a, b, pb, n, seeds=SEEDS5)
            if c: conf.append(f"{pb} {c['pct']:+.0f}% ({c['n_neg']}/{c['n_blocks']})"); crow.append(dict(contrast=name, reg="등록", probe=pb, scope="pooled5", op="t_ref", **c))
        P(f"[등록] {name:38s}: {c0['pct']:+6.1f}% [{c0['ci_lo_pct']:+.1f}, {c0['ci_hi_pct']:+.1f}] {c0['verdict']} (블록 {c0['n_blocks']}, 감소 {c0['n_neg']}/{c0['n_blocks']}; {c0['by_block']}) || " + " · ".join(conf))
        crow.append(dict(contrast=name, reg="등록", probe="p365ex", scope="pooled5", op="t_ref", **c0))
        for det in ("waam", "v8n"):
            c = contrast(a, b, "p365ex", N_P365_EX, dets=(det,), seeds=SEEDS5)
            if c: crow.append(dict(contrast=name, reg="등록", probe="p365ex", scope=det + "5", op="t_ref", **c)); P(f"      [{det}] {c['pct']:+.1f}% [{c['ci_lo_pct']:+.1f}, {c['ci_hi_pct']:+.1f}] {c['verdict']} ({c['n_neg']}/{c['n_blocks']})")
        c = contrast(a, b, "p365ex", N_P365_EX, nm="025", seeds=SEEDS5)
        if c: crow.append(dict(contrast=name, reg="등록", probe="p365ex", scope="pooled5", op="conf0.25", **c))
    pd.DataFrame(crow).to_csv(f"{A.out}/far_contrasts_{A.tag}.csv", index=False)

# ---- 10/18 사전 등록(cl5, scripts/a5k_cl5.sh 헤더; 문서 71): 논문 §0 주장 2~4 근거 대비 [5 seed] (블록 = detector × seed 3~7 = 10).
#      cl5 run(ndup1000·nGr10x100·nGr30x33·nOc1000·nOr100x10 의 seed 6·7)이 하나도 없으면 아무것도 내지 않는다(기존 출력 불변 — 회귀 _regress_261018c 로 확인).
#      대비 = 기존 등록 K1·K1b·K11a~c·K14a~e·K15a~c 13개의 [5 seed]판. 약한 쪽 규칙은 결과 문서에서 두 tag 맞대어 적용.
_CL5 = ("ndup1000", "nGr10x100", "nGr30x33", "nOc1000", "nOr100x10")
if any((det, t, s) in IDX for det in ("waam", "v8n") for t in _CL5 for s in (6, 7)):
    CONTRASTS_C5 = [("K1  DUP1000 − Base [5 seed]", "ndup1000", "base"), ("K1b G1000 − DUP1000 [5 seed]", "nGc1000", "ndup1000"),
                    ("K11a G10x100 − G100x10 [5 seed]", "nGr10x100", "nGr100x10"), ("K11b G10x100 − G1000 [5 seed]", "nGr10x100", "nGc1000"), ("K11c G10x100 − Base [5 seed]", "nGr10x100", "base"),
                    ("K14a O1000 − G1000 [5 seed]", "nOc1000", "nGc1000"), ("K14b O1000 − Base [5 seed]", "nOc1000", "base"), ("K14c O100x10 − O1000 [5 seed]", "nOr100x10", "nOc1000"),
                    ("K14d O1000 − S1000 [5 seed]", "nOc1000", "n3c1000"), ("K14e O100x10 − G100x10 [5 seed]", "nOr100x10", "nGr100x10"),
                    ("K15a G30x33 − G100x10 [5 seed]", "nGr30x33", "nGr100x10"), ("K15b G30x33 − G10x100 [5 seed]", "nGr30x33", "nGr10x100"), ("K15c G30x33 − Base [5 seed]", "nGr30x33", "base")]
    P("\n== cl5 주장 2~4 근거 대비 [5 seed] (블록 = detector × seed 3~7 = 10; 10/18 사전 등록 문서 71)")
    for name, a, b in CONTRASTS_C5:
        c0 = contrast(a, b, "p365ex", N_P365_EX, seeds=SEEDS5)
        if c0 is None or c0["n_blocks"] < 10: P(f"[등록] {name:38s}: 대기(블록 {0 if c0 is None else c0['n_blocks']}/10)"); continue
        conf = []
        for pb, n in PROBES[1:4]:
            c = contrast(a, b, pb, n, seeds=SEEDS5)
            if c: conf.append(f"{pb} {c['pct']:+.0f}% ({c['n_neg']}/{c['n_blocks']})"); crow.append(dict(contrast=name, reg="등록", probe=pb, scope="pooled5", op="t_ref", **c))
        P(f"[등록] {name:38s}: {c0['pct']:+6.1f}% [{c0['ci_lo_pct']:+.1f}, {c0['ci_hi_pct']:+.1f}] {c0['verdict']} (블록 {c0['n_blocks']}, 감소 {c0['n_neg']}/{c0['n_blocks']}; {c0['by_block']}) || " + " · ".join(conf))
        crow.append(dict(contrast=name, reg="등록", probe="p365ex", scope="pooled5", op="t_ref", **c0))
        for det in ("waam", "v8n"):
            c = contrast(a, b, "p365ex", N_P365_EX, dets=(det,), seeds=SEEDS5)
            if c: crow.append(dict(contrast=name, reg="등록", probe="p365ex", scope=det + "5", op="t_ref", **c)); P(f"      [{det}] {c['pct']:+.1f}% [{c['ci_lo_pct']:+.1f}, {c['ci_hi_pct']:+.1f}] {c['verdict']} ({c['n_neg']}/{c['n_blocks']})")
        c = contrast(a, b, "p365ex", N_P365_EX, nm="025", seeds=SEEDS5)
        if c: crow.append(dict(contrast=name, reg="등록", probe="p365ex", scope="pooled5", op="conf0.25", **c))
    pd.DataFrame(crow).to_csv(f"{A.out}/far_contrasts_{A.tag}.csv", index=False)

# ---- seed 간 변동 (baseline) ----
P('\n== baseline seed 간 변동 (t_ref): 오경보 이미지 수와 CV')
for det in ('waam', 'v8n', 'v8s'):
    g = D[(D.det == det) & (D.tag == 'base') & D.seed.isin(BASE_SEEDS)].sort_values('seed')
    for pb, n in PROBES:
        if f'{pb}_alarm_t' in g and g[f'{pb}_alarm_t'].notna().all():
            x = g[f'{pb}_alarm_t'].values.astype(float); P(f'[{det}] {pb:7s} {x.astype(int).tolist()} mean {x.mean():.0f} cv {x.std(ddof=1)/x.mean()*100:.0f}%')
open(f'{A.out}/far_report_{A.tag}.txt', 'w').write('\n'.join(lines) + '\n')
print(f'-> {A.out}/far_runs_{A.tag}.csv far_arms far_contrasts far_p365_groups far_report')
