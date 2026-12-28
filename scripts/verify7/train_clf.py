#!/usr/bin/env python
"""7장 verifier 학습 (7.1.3~7.1.5, 7.3.1). D-Fire Train crop 만 학습, D-Fire Validation = Val loss 기준 ckpt 선택·early stop(patience 10).
4그룹 WeightedRandomSampler w_g=1/n_g, num_samples=N(d,s), Val 미적용. HP 224 / bs 32 / AdamW 1e-4 / 50 ep / ImageNet-1K 고정 초기 가중치.
paired seed: 초기화·sampler·DataLoader seed = detector seed (7.1.3). 원문 미규정 → 증강 없음 / 평균 BCE / wd 0.
python scripts/verify7/train_clf.py --det WAE-YOLO --seed 0 --backbone effb0 --ratio 2.0 --cond full [--device cuda:0] [--mmdd 0925 --version 1]
출력: runs/verify7/ckpt/<7.6.1 파일명>.pt + _log.csv + _summary.json"""
import argparse, json, os, sys, time, random
import numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CropDS, build_model, ckpt_name, count_params, load_crop_manifest, CONDS, BACKBONES, DETS

ap = argparse.ArgumentParser()
ap.add_argument('--det', required=True, choices=DETS); ap.add_argument('--seed', type=int, required=True)
ap.add_argument('--backbone', required=True, choices=list(BACKBONES)); ap.add_argument('--ratio', type=float, required=True)
ap.add_argument('--cond', required=True, choices=CONDS)
ap.add_argument('--crop_root', default='runs/verify7/crops'); ap.add_argument('--out_dir', default='runs/verify7/ckpt')
ap.add_argument('--epochs', type=int, default=50); ap.add_argument('--bs', type=int, default=32)
ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--wd', type=float, default=0.0); ap.add_argument('--patience', type=int, default=10)
ap.add_argument('--device', default='cuda:0'); ap.add_argument('--workers', type=int, default=6)
ap.add_argument('--mmdd', default=time.strftime('%m%d')); ap.add_argument('--version', type=int, default=1)
ap.add_argument('--limit', type=int, default=0, help='개발용: 그룹당 N crop'); ap.add_argument('--deterministic', action='store_true')
ap.add_argument('--extra_train', nargs='*', default=[], help='[탐색 E] 추가 학습 crop manifest (외부 negative) — 7.1.1 밖, 비정본'); ap.add_argument('--drop_dfire_fp', action='store_true', help='[탐색 E2] D-Fire FP 를 학습에서 제외(TP + 외부 negative 만)')
ap.add_argument('--save_all', action='store_true', help='진단용: epoch 별 ckpt 저장 (_epNN.pt)'); ap.add_argument('--neg_types', default='', help='진단용: 학습 negative 를 이 FP 유형만으로 (예 Background)')
A = ap.parse_args()

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
seed_all(A.seed)
if A.deterministic: torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
dev = torch.device(A.device if torch.cuda.is_available() else 'cpu')
base = os.path.join(A.crop_root, f'{A.det}_seed{A.seed}', f'r{A.ratio:g}')
tr = load_crop_manifest(os.path.join(base, 'crop_manifest_train.csv'), A.cond); va = load_crop_manifest(os.path.join(base, 'crop_manifest_validation.csv'), A.cond)
assert tr.split.eq('train').all() and va.split.eq('validation').all() and not set(tr.detection_id) & set(va.detection_id)
assert (tr.detector == A.det).all() and (tr.detector_seed == A.seed).all(), 'detector/seed 불일치 (7.1.3 교차 적용 금지)'
assert not tr.crop_path.str.contains('places365|/test/').any(), '금지 경로 (7.1.1)'
if A.drop_dfire_fp: tr = tr[tr.TP_FP == 'TP'].reset_index(drop=True); print('DIAG drop_dfire_fp: train TP only', len(tr), flush=True)
for xf in A.extra_train:
    ex = load_crop_manifest(xf, A.cond); assert not ex.crop_path.str.contains('places365').any(), 'Places365 금지'; tr = pd.concat([tr, ex], ignore_index=True); print('DIAG extra_train', xf, len(ex), 'rows → train N', len(tr), flush=True)
if A.neg_types:
    tr = tr[(tr.TP_FP == 'TP') | tr.FP_type.isin(A.neg_types.split(','))].reset_index(drop=True); print('DIAG neg_types', A.neg_types, 'train N', len(tr), flush=True)
if A.limit:
    tr = tr.groupby(['pred_class', 'TP_FP']).head(A.limit); va = va.groupby(['pred_class', 'TP_FP']).head(A.limit)
ds_tr, ds_va = CropDS(tr, A.cond), CropDS(va, A.cond)

n_g = np.bincount(ds_tr.g, minlength=4); assert (n_g > 0).all(), f'표본 0 그룹 {dict(zip(CropDS.GROUP_NAMES, n_g))} → 지도교수 보고 (7.1.5)'
w = (1.0 / n_g)[ds_tr.g]
gen = torch.Generator().manual_seed(A.seed)
sampler = torch.utils.data.WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(ds_tr), replacement=True, generator=gen)
def wif(wid):
    s = A.seed * 1000 + wid; np.random.seed(s); random.seed(s)
dl_tr = torch.utils.data.DataLoader(ds_tr, batch_size=A.bs, sampler=sampler, num_workers=A.workers, drop_last=False, worker_init_fn=wif, generator=gen, pin_memory=True)
dl_va = torch.utils.data.DataLoader(ds_va, batch_size=64, shuffle=False, num_workers=A.workers, pin_memory=True)
steps = len(dl_tr)
net, winit = build_model(A.backbone); net.to(dev); n_params = count_params(net)
print(f'{A.det} s{A.seed} {A.backbone}({n_params:,} params) r{A.ratio:g} {A.cond} | N={len(ds_tr)} n_g={dict(zip(CropDS.GROUP_NAMES, n_g.tolist()))} steps/ep={steps} | val {len(ds_va)} | {dev}', flush=True)

opt = torch.optim.AdamW(net.parameters(), lr=A.lr, weight_decay=A.wd); crit = nn.BCEWithLogitsLoss()
name = ckpt_name(A.det, A.seed, A.backbone, A.ratio, A.cond, A.mmdd, A.version); stem = os.path.join(A.out_dir, name[:-3]); os.makedirs(A.out_dir, exist_ok=True)
best, best_ep, bad, log = float('inf'), -1, 0, []
for ep in range(A.epochs):
    net.train(); t0 = time.time(); tl = 0.0; gs = np.zeros(4, int)
    for x, y, g in dl_tr:
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        opt.zero_grad(set_to_none=True); l = crit(net(x).squeeze(1), y); l.backward(); opt.step(); tl += l.item(); gs += np.bincount(g.numpy(), minlength=4)
    net.eval(); vl = 0.0; n = 0; corr = 0
    with torch.no_grad():
        for x, y, _ in dl_va:
            o = net(x.to(dev, non_blocking=True)).squeeze(1); y = y.to(dev); vl += crit(o, y).item() * len(y); n += len(y); corr += ((o > 0).float() == y).sum().item()
    vl /= max(1, n)
    log.append(dict(epoch=ep, train_loss=tl / max(1, steps), val_loss=vl, val_acc=corr / max(1, n), sampled_groups=gs.tolist(), sec=round(time.time() - t0, 1)))
    print(log[-1], flush=True)
    if A.save_all: torch.save(dict(state=net.state_dict(), backbone=A.backbone, ratio=A.ratio, cond=A.cond, det=A.det, seed=A.seed, epoch=ep, val_loss=vl, n_params=n_params, init_weights=winit, args=vars(A)), f'{stem}_ep{ep:02d}.pt')
    if vl < best:
        best, best_ep, bad = vl, ep, 0
        torch.save(dict(state=net.state_dict(), backbone=A.backbone, ratio=A.ratio, cond=A.cond, det=A.det, seed=A.seed, epoch=ep, val_loss=vl, n_params=n_params, init_weights=winit, args=vars(A)), stem + '.pt')
    else: bad += 1
    if bad >= A.patience:
        print(f'early stop @ep{ep} (best ep{best_ep} val_loss {best:.5f})', flush=True); break
pd.DataFrame(log).to_csv(stem + '_log.csv', index=False)
json.dump(dict(ckpt=stem + '.pt', det=A.det, seed=A.seed, backbone=A.backbone, ratio=A.ratio, cond=A.cond, n_params=n_params, best_epoch=best_ep, best_val_loss=best, epochs_run=len(log),
               N_train=len(ds_tr), n_g=dict(zip(CropDS.GROUP_NAMES, n_g.tolist())), n_val=len(ds_va), steps_per_epoch=steps, init_weights=winit,
               hp=dict(imgsz=224, bs=A.bs, opt='AdamW', lr=A.lr, wd=A.wd, epochs=A.epochs, patience=A.patience, aug='none', loss='BCEWithLogits(mean)', sampling='weighted 4-group w=1/n_g, num_samples=N'),
               args=vars(A)), open(stem + '_summary.json', 'w'), indent=1)
print(f'best ep {best_ep} val_loss {best:.5f} -> {stem}.pt')
