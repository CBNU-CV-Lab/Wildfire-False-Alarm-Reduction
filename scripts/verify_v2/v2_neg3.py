#!/usr/bin/env python
"""문서 73 실험 1 — verifier 음성 분해(출처·표본 수·오류 유형). v2.py 를 수정하지 않고 pick() 만 바꿔 v2.train/score 를 호출한다.
  run 마다 pred_class c(0=smoke, 1=fire)별 N_c = min(V_ext 학습 음성 수_c, 내부 배경 FP 수_c).
  내부 배경 FP = D-Fire Train FP 중 같은 이미지의 모든 GT 박스와 IoU < 0.1 (GT 없는 이미지 포함).
  세 변형(양성·HP·검증 규칙 동일, 학습 음성 수 = N_c 로 동일):
    in_rN  : D-Fire Train FP(전 유형)에서 N_c 무작위       — 검증 음성 = D-Fire Val FP (V_in 과 동일)
    in_bgN : 내부 배경 FP 에서 N_c 무작위                   — 검증 음성 = D-Fire Val FP
    ext_N  : V_ext 학습 음성(g10000 vtrain 검출)에서 N_c 무작위 — 검증 음성 = g10000 vval 검출 (V_ext 와 동일)
  추출 seed = detector seed × 10 + k (k = 1, 2, 3). 산출: runs/verify_v2/<run>/V_<tag>*.pt|json, scores_<tag>_*.parquet, neg3_info_<tag>.json
사용: python v2_neg3.py --run waam_dfireF1_s3_a5k --tag in_bgN --device cuda:0"""
import argparse, json, os, sys, numpy as np, pandas as pd
from PIL import Image
ROOT = os.getcwd(); sys.path.insert(0, 'scripts/verify_v2'); sys.path.insert(0, 'scripts/verify7')
import v2
ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True); ap.add_argument('--tag', required=True, choices=['in_rN', 'in_bgN', 'ext_N'])
ap.add_argument('--device', default='cuda:0'); ap.add_argument('--workers', type=int, default=6); ap.add_argument('--dry', action='store_true'); A = ap.parse_args()
out = f'{v2.V2}/{A.run}'; seed = v2.seed_of(A.run); K = {'in_rN': 1, 'in_bgN': 2, 'ext_N': 3}[A.tag]
LAB, IMG = 'data/dfire_g2_train_dir/labels/', 'data/dfire_g2_train_dir/images/'
def gts(f):
    p = LAB + os.path.splitext(f)[0] + '.txt'; b = []
    if os.path.exists(p) and open(p).read().strip():
        with Image.open(IMG + f) as im: W, H = im.size
        for l in open(p):
            s = l.split()
            if len(s) >= 5: x, y, w, h = map(float, s[1:5]); b.append(((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H))
    return b
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i; return i / u if u > 0 else 0.0
M = pd.read_csv(f'{out}/crop_manifest.csv'); tr = M[M.split == 'train']
fp = tr[(tr.kind == 'FP') & (tr.source == 'dfire')].copy(); G = {}
fp['maxiou'] = [max([iou((x1, y1, x2, y2), g) for g in G.setdefault(f, gts(f))], default=0.0) for f, x1, y1, x2, y2 in fp[['image_file', 'pred_x1', 'pred_y1', 'pred_x2', 'pred_y2']].itertuples(index=False)]
bg = fp[fp.maxiou < 0.1]; ext = tr[tr.kind == 'EXT']
N = {c: int(min((ext.pred_cls == c).sum(), (bg.pred_cls == c).sum())) for c in (0, 1)}
pool = {'in_rN': fp, 'in_bgN': bg, 'ext_N': ext}[A.tag]; rs = np.random.RandomState(seed * 10 + K)
negs = pd.concat([pool[pool.pred_cls == c].iloc[rs.choice(int((pool.pred_cls == c).sum()), size=N[c], replace=False)] for c in (0, 1)])
info = dict(run=A.run, tag=A.tag, seed=seed, draw_seed=seed * 10 + K, N_per_class={'smoke': N[0], 'fire': N[1]},
            pools={'dfire_FP_all': {int(c): int(n) for c, n in fp.pred_cls.value_counts().items()}, 'dfire_FP_bg_iou_lt_0.1': {int(c): int(n) for c, n in bg.pred_cls.value_counts().items()}, 'ext': {int(c): int(n) for c, n in ext.pred_cls.value_counts().items()}},
            sampled_maxiou_mean=float(negs.maxiou.mean()) if 'maxiou' in negs else None)
print('[neg3]', json.dumps(info), flush=True)
if A.dry: sys.exit(0)
_orig = v2.pick
def pick_n(M_, variant, split, neg_list=None):
    if split != 'train': return _orig(M_, variant, split)
    m = M_[M_.split == 'train']; return pd.concat([m[m.kind == 'TP'], m[m.crop_id.isin(set(negs.crop_id))]], ignore_index=True)
v2.pick = pick_n
ns = argparse.Namespace(run=A.run, variant='ext' if A.tag == 'ext_N' else 'in', tag=A.tag, device=A.device, workers=A.workers, neg_list=None)
v2.train(ns); json.dump(info, open(f'{out}/neg3_info_{A.tag}.json', 'w'), indent=1); v2.score(ns)
