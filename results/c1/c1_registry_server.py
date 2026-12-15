#!/usr/bin/env python
"""교수 C1 지시서 v3 §3.2·§10 — C1_01_run_registry.csv · C1_02_run_level_metrics_a5k.csv (A5000 세대만; 3080 세대는 hn_summary 기반 별도 표).
  읽기 전용: run 디렉터리(args.yaml·results.csv), 학습 리스트, far_runs_<tag>.csv 를 읽어 새 파일만 쓴다(판정 없음).
  n_added_entries = 학습 리스트 줄 수 − 13,776(D-Fire train). n_added_unique = 추가 항목의 원본 이미지 수(심링크는 실제 경로로 풀어서 셈).
  batch_iterations(구 actual_training_steps, 2026-10-28 개명·문서 85 §1) = 실행 epoch 수 × ceil(학습 리스트 장수 / batch) (ultralytics 는 마지막 batch 를 버리지 않음; 조기 종료 시 실행 epoch 만).
  optimizer_updates_est = round(batch_iterations / 4): batch 16·nbs 64 라 accumulate = 4 (ultralytics/engine/trainer.py:343,441). 워밍업 3 epoch 동안 accumulate 가 1→4 로 보간되므로 실제 갱신 수는 이 값보다 조금 많다(하한 추정). 같은 N 끼리는 비율이 같아 대조에는 영향 없음.
  selection 에 DUPP(문서 84)·DUPR(문서 87) 추가.
  source = 추가 항목의 실제 경로(심링크 해제)의 디렉터리로 판정(SRC). selection = arm 태그 규칙(SEL; 정의는 각 등록 문서).
사용: python c1_registry.py --tag <far_rescore tag> --out <dir>"""
import argparse, glob, hashlib, math, os, re, numpy as np, pandas as pd
# (원래 서버 저장소 루트로 이동하던 줄; 저장소 루트에서 실행)
ap = argparse.ArgumentParser(); ap.add_argument('--tag', required=True); ap.add_argument('--out', required=True); A = ap.parse_args(); os.makedirs(A.out, exist_ok=True)
F = pd.read_csv(f'runs/analysis_43/far_runs_{A.tag}.csv')
BASE_N = 13776
SRC = {'gpool/images': 'COCO(G 풀)', 'opool/images': 'OpenImages(O 풀)', 'neg3/images': 'Commons(S·HN 풀)', 'DFire2/train/images': 'D-Fire train(복제)', 'FASDD/images': 'FASDD(평가셋!)'}   # 실제 경로의 디렉터리로 판정(10/22 전수: 이 5개뿐)
SEL = [(r'^base$', 'none'), (r'^ndup\d+$', 'DUP(D-Fire 무화재 복제)'), (r'^ndupp\d+$', 'DUPP(D-Fire 화재 포함 복제)'), (r'^ndupr\d+$', 'DUPR(D-Fire 구성 유지 복제)'), (r'^nGc\d+$', 'RAND(g10000 앞부분)'), (r'^nGc1000r[ABC]$', 'RAND(재추출 목록)'),
       (r'^nGr\d+x\d+(r[ABC])?$', 'RAND 반복(고유 수 축소)'), (r'^nOc1000$', 'RAND'), (r'^nOr100x10$', 'RAND 반복'), (r'^nNH1000$', 'NH(하늘·구름 선별)'),
       (r'^n3c\d+$', 'S(혼동 장면, 장면 비율 고정)'), (r'^n3c\d+(fir|smk)$', 'S 클래스 분리 arm(문서 참조)'), (r'^n3E1000$', 'EASY'), (r'^n3H1000$', 'HARD'), (r'^n3HS1000$', 'HS'),
       (r'^nGH1000$', 'HARD(detector 점수, G 풀)'), (r'^nCLR1000$', 'CL-RAND(군집 다양성)'), (r'^nCLH1000$', 'CL-HARD(군집 다양성+점수)'), (r'^n3cG3600$', 'S3600+G3600'), (r'^nCF1000$', 'CF(같은 출처 혼동 장면)')]
def sel(t): return next((v for k, v in SEL if re.match(k, t)), '미분류')
def src(paths):
    c = {}
    for p in paths:
        dn = os.path.dirname(p); s = next((v for k, v in SRC.items() if dn.endswith(k)), '기타:' + dn)
        c[s] = c.get(s, 0) + 1
    return '+'.join(f'{k}({v})' for k, v in sorted(c.items(), key=lambda x: -x[1]))
cache = {}
def listinfo(data_yaml):
    if data_yaml in cache: return cache[data_yaml]
    tr = [l.split(':', 1)[1].strip() for l in open(data_yaml) if l.startswith('train:')][0]
    lines = [l.strip() for l in open(tr) if l.strip()]; extra = lines[BASE_N:] if len(lines) > BASE_N else []
    real = [os.path.realpath(p) for p in extra]
    info = dict(train_list=os.path.relpath(tr), train_list_md5=hashlib.md5(''.join(l + '\n' for l in lines).encode()).hexdigest()[:8], n_train=len(lines),
                n_added_entries=len(extra), n_added_unique=len(set(real)), source=src(real) if real else 'none')
    cache[data_yaml] = info; return info
rows = []
for r in F.itertuples():
    d = f'runs/detect/runs/{r.run}'; args = dict(l.split(':', 1) for l in open(f'{d}/args.yaml') if ':' in l); args = {k.strip(): v.strip() for k, v in args.items()}
    li = listinfo(args['data']); ep = sum(1 for _ in open(f'{d}/results.csv')) - 1; bs = int(args['batch'])
    rows.append(dict(run_id=r.run, generation='A5000', detector={'waam': 'WAAM', 'v8n': 'YOLOv8n', 'v8s': 'YOLOv8s'}[r.det], seed=r.seed, train_arm=r.tag,
                     selection=sel(r.tag), **li, epochs_cfg=int(args['epochs']), epochs_run=ep, early_stopped=ep < int(args['epochs']), batch=bs,
                     iterations_per_epoch=math.ceil(li['n_train'] / bs), batch_iterations=ep * math.ceil(li['n_train'] / bs), optimizer_updates_est=round(ep * math.ceil(li['n_train'] / bs) / 4),
                     baseline_run_id=f'{r.det}_dfireF1_s{r.seed}_a5k', baseline_exists=bool(((F.det == r.det) & (F.tag == 'base') & (F.seed == r.seed)).any()),
                     reference_recall=round(r.R_ref, 4), selected_threshold=round(r.t_ref, 4), threshold_rule='D-Fire Val overall recall = R_ref (det별 Base 평균), Val 에서만 선택',
                     weights=f'{d}/weights/best.pt'))
R = pd.DataFrame(rows); R.to_csv(f'{A.out}/C1_01_run_registry.csv', index=False)
EV = [('Places365 exVolc', 'p365ex', 36400, 'p365ex_boxFP_t', None), ('FASDD-UAV val(무화재)', 'fasdd', 3995, 'fasdd_boxFP_t', ('R_fasdd_fire_t', 'R_fasdd_smoke_t')),
      ('D-Fire Test(무화재)', 'dtest', 2005, 'dtest_boxFP_t', ('R_test_fire_t', 'R_test_smoke_t')), ('SkyFinder600v2', 'sky', 30511, None, None), ('COCO probe gprobe3000', 'coco', 3000, None, None)]
m = []
for r in F.to_dict('records'):
    for name, k, n, box, rc in EV:
        a = r.get(f'{k}_alarm_t')
        m.append(dict(run_id=r['run'], generation='A5000', detector=r['det'], seed=r['seed'], train_arm=r['tag'], protocol='imageFAR_fixedR(t_ref)', eval_set=name,
                      eval_n_nonfire=n, fa_image_count=a, far_pct=None if pd.isna(a) else round(100 * a / n, 4), fp_boxes=r.get(box) if box else None,
                      recall_fire=r.get(rc[0]) if rc else None, recall_smoke=r.get(rc[1]) if rc else None, val_recall_fire=r['R_val_fire_t'], val_recall_smoke=r['R_val_smoke_t'],
                      sky_camera_far=r.get('sky_camfar_t') if k == 'sky' else None, selected_threshold=r['t_ref'], baseline_run_id=f"{r['det']}_dfireF1_s{r['seed']}_a5k", far_source=f'far_runs_{A.tag}.csv'))
M = pd.DataFrame(m); M.to_csv(f'{A.out}/C1_02_run_level_metrics_a5k.csv', index=False)
print(f'registry {len(R)} runs | metrics {len(M)} rows | arms {R.train_arm.nunique()} | 미분류 {sorted(R[R.selection == "미분류"].train_arm.unique())} | 기타 출처 {sorted(set(s for s in R.source if "기타" in s))[:5]}')
print(R.groupby(['train_arm']).agg(n=('run_id', 'size'), n_train=('n_train', 'first'), uniq=('n_added_unique', 'first'), src=('source', 'first'), iters=('batch_iterations', 'median'), upd=('optimizer_updates_est', 'median'), early=('early_stopped', 'sum')).to_string())
