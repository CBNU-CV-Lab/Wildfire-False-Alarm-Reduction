#!/usr/bin/env python
"""Fire R1 E3 표본 추출(문서 93 §3, 결과 열람 전 고정). Places365-exVolc(36,400장)에서 한쪽만 경보한 이미지를 모으고 층별로 뽑는다.
비교(기존 운용점, A5000 기존 캐시 재사용, 새 추론 없음):
  C1 = G3600(nGc3600) vs DUP3600(ndup3600), 경보 = conf ≥ t_ref(far_runs_w87.csv)
  C3-Base / C3-HN3600 = D vs V-ext(C3_04_final_config_261018s67.json): 후보 c ≥ 0.25, D = c ≥ t_D, V-ext = g ≥ t_V, g = inf(c ≥ u) 또는 c·v
층 = 비교 3 × 탐지기 2 × 방향 2(A만 경보 / B만 경보) = 12층. 모집단 = seed 3~7 중 한 번이라도 그 방향으로 불일치한 이미지.
기존 판정 재사용: 최종 120장(p365_realfire_A_case5.txt) = 불·연기. 그 밖에는 그 이미지의 경보 상자(그 비교·탐지기, seed 3~7, 두 조건)가 전부 기존 단위(units.json)와
  IoU ≥ 0.6으로 연결되면 기존 판정을 쓴다(Ambiguous 하나라도 = 모호, 아니면 비화재; Fire/Smoke 단위가 있는데 120장 밖이면 'existing_conflict'로 표시하고 새로 판정).
표본: 층마다 미판정 이미지를 RandomState(261214) 순열로 섞어 앞 30장(30장 미만이면 전수). 여러 층의 같은 이미지는 한 번만 판정.
검증: run별 경보 수가 far_runs_w87.csv(C1)·C3_05_results_by_seed_261018s67.csv(C3)와 같아야 한다(다르면 중단).
사용: python scripts/r1_e3_build.py → runs/analysis_r1/e3/"""
import json, os, numpy as np, pandas as pd
OUT = 'runs/analysis_r1/e3'; os.makedirs(OUT, exist_ok=True)
R = 'runs/detect/runs'; V2 = 'runs/verify_v2'; SEEDS = range(3, 8); DETS = ('waam', 'v8n')
cats = [l.split()[0] for l in open('data/places365/meta/categories_places365.txt')]
volc = {l.split()[0] for l in open('data/places365/meta/places365_val.txt') if cats[int(l.split()[1])] == '/v/volcano'}; assert len(volc) == 100
F120 = set(l.strip() for l in open('data/places365_realfire_120.txt') if l.strip()); assert len(F120) == 120
T = pd.read_csv('runs/analysis_43/far_runs_w87.csv').set_index('run')
CFG = json.load(open('runs/analysis_62/C3_04_final_config_261018s67.json'))['per_run_cond']
C305 = pd.read_csv('runs/analysis_62/C3_05_results_by_seed_261018s67.csv').set_index(['run', 'cond'])
BC = ['image_file', 'pred_idx', 'pred_conf', 'pred_x1', 'pred_y1', 'pred_x2', 'pred_y2']
def boxes(run):
    p = pd.read_parquet(f'{R}/{run}/eval/places365_c10/per_box.parquet'); p = p[(p.row_type == 'pred') & ~p.image_file.isin(volc)].copy()
    p['pred_idx'] = p.pred_idx.astype(int); return p[BC]
alarm = {}  # (comp, det, seed, side) -> DataFrame of alarm boxes
chk = []
for det in DETS:
    for s in SEEDS:
        for side, tag in (('G3600', 'nGc3600'), ('DUP3600', 'ndup3600')):
            run = f'{det}_dfireF1{tag}_s{s}_a5k'; p = boxes(run); a = p[p.pred_conf >= float(T.loc[run, 't_ref'])]
            alarm[('C1', det, s, side)] = a; chk.append((run, side, a.image_file.nunique(), int(T.loc[run, 'p365ex_alarm_t'])))
        for comp, tag in (('C3-Base', ''), ('C3-HN3600', 'n3c3600')):
            run = f'{det}_dfireF1{tag}_s{s}_a5k'; p = boxes(run); p = p[p.pred_conf >= 0.25]
            v = pd.read_parquet(f'{V2}/{run}/scores_ext_places365_c10.parquet', columns=['image_file', 'pred_idx', 'v']); v['pred_idx'] = v.pred_idx.astype(int)
            p = p.merge(v, on=['image_file', 'pred_idx'], how='left', validate='one_to_one'); assert p.v.notna().all(), run
            c = p.pred_conf.values; cv = CFG[f'{run}|Vext']; g = np.where(c >= cv['u_d'], np.inf, c * p.v.values)
            for side, keep, key in (('D', c >= CFG[f'{run}|D']['t'], 'D'), ('V-ext', g >= cv['t'], 'Vext')):
                a = p[keep]; alarm[(comp, det, s, side)] = a; chk.append((run, side, a.image_file.nunique(), int(C305.loc[(run, key), 'p365_alarm'])))
bad = [x for x in chk if x[2] != x[3]]
print(f'검증: run·조건 {len(chk)}건, 경보 수 불일치 {len(bad)}', bad[:4]); assert not bad
pd.DataFrame(chk, columns=['run', 'side', 'alarm_images', 'alarm_registered']).to_csv(f'{OUT}/E3_alarm_check.csv', index=False)
# 불일치 이미지
COMPS = {'C1': ('G3600', 'DUP3600'), 'C3-Base': ('D', 'V-ext'), 'C3-HN3600': ('D', 'V-ext')}
rows = []
for comp, (A, B) in COMPS.items():
    for det in DETS:
        for s in SEEDS:
            ia = set(alarm[(comp, det, s, A)].image_file); ib = set(alarm[(comp, det, s, B)].image_file)
            for f in ia - ib: rows.append(dict(comparison=comp, detector=det, seed=s, image_file=f, direction=f'{A}_only'))
            for f in ib - ia: rows.append(dict(comparison=comp, detector=det, seed=s, image_file=f, direction=f'{B}_only'))
DIS = pd.DataFrame(rows); DIS.to_csv(f'{OUT}/E3_discordant_by_seed.csv', index=False)
# 기존 판정 연결
U = json.load(open('runs/verify7/final/ch10/manual/units.json'))['units']
J = {}
for l in open('runs/verify7/final/ch10/manual/judgments.jsonl'):
    d = json.loads(l); J[d['uid']] = d['final'] or d['judgment']
units_by_img = {}
for u in U: units_by_img.setdefault(os.path.basename(u['image_path']), []).append((u['box'], J.get(u['uid'], '')))
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)
def existing(comp, det, f):
    if f in F120: return 'fire_smoke', 'F120'
    us = units_by_img.get(f)
    if not us: return '', 'no_unit'
    labs = set()
    for s in SEEDS:
        for side in COMPS[comp]:
            a = alarm[(comp, det, s, side)]; a = a[a.image_file == f]
            for b in a[['pred_x1', 'pred_y1', 'pred_x2', 'pred_y2']].values:
                best = max(us, key=lambda u: iou(b, u[0]))
                if iou(b, best[0]) < 0.6 or not best[1]: return '', 'unlinked_box'
                labs.add(best[1])
    if labs & {'Fire', 'Smoke'}: return '', 'existing_conflict'
    return ('ambiguous' if 'Ambiguous' in labs else 'non_fire'), 'units'
POP = DIS.groupby(['comparison', 'detector', 'direction', 'image_file']).seed.agg(lambda x: ','.join(map(str, sorted(x)))).reset_index().rename(columns={'seed': 'seeds'})
POP['n_seeds'] = POP.seeds.str.count(',') + 1
ex = [existing(c, d, f) for c, d, f in zip(POP.comparison, POP.detector, POP.image_file)]
POP['existing_label'] = [e[0] for e in ex]; POP['existing_source'] = [e[1] for e in ex]
POP['stratum'] = POP.comparison + '|' + POP.detector + '|' + POP.direction
POP['selected'] = False; POP['sample_rank'] = -1
rs = np.random.RandomState(261214)
for st in sorted(POP.stratum.unique()):
    idx = POP.index[(POP.stratum == st) & (POP.existing_label == '')]
    files = sorted(POP.loc[idx, 'image_file']); perm = rs.permutation(len(files)); pick = [files[i] for i in perm[:30]]
    m = POP.index[(POP.stratum == st) & POP.image_file.isin(pick)]; POP.loc[m, 'selected'] = True
    POP.loc[m, 'sample_rank'] = [pick.index(f) for f in POP.loc[m, 'image_file']]
POP.to_csv(f'{OUT}/E3_population.csv', index=False)
S = POP.groupby('stratum').agg(population=('image_file', 'size'), existing_F120=('existing_source', lambda x: (x == 'F120').sum()),
                                existing_units=('existing_source', lambda x: (x == 'units').sum()), unjudged=('existing_label', lambda x: (x == '').sum()),
                                selected=('selected', 'sum')).reset_index()
S.to_csv(f'{OUT}/E3_strata.csv', index=False); print(S.to_string(index=False))
todo = sorted(set(POP[POP.selected].image_file)); print('판정할 고유 이미지', len(todo), '| 층 슬롯', int(POP.selected.sum()))
# 판정 패키지용: 이미지별 경보 상자 합집합(모든 비교·탐지기·seed·조건; 조건 정보 없음)
bx = []
for k, a in alarm.items():
    a = a[a.image_file.isin(todo)]; bx += [(f, x1, y1, x2, y2) for f, x1, y1, x2, y2 in a[['image_file', 'pred_x1', 'pred_y1', 'pred_x2', 'pred_y2']].values]
B = pd.DataFrame(bx, columns=['image_file', 'x1', 'y1', 'x2', 'y2'])
keep = []
for f, g in B.groupby('image_file'):
    acc = []
    for b in g[['x1', 'y1', 'x2', 'y2']].values:
        if all(iou(b, c) < 0.6 for c in acc): acc.append(b)
    keep += [(f, *c) for c in acc]
pd.DataFrame(keep, columns=['image_file', 'x1', 'y1', 'x2', 'y2']).to_csv(f'{OUT}/E3_todo_boxes.csv', index=False)
order = list(np.random.RandomState(261215).permutation(todo))
pd.DataFrame({'no': range(1, len(order) + 1), 'image_file': order}).to_csv(f'{OUT}/E3_todo_order.csv', index=False)
