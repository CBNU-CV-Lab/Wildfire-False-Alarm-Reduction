#!/usr/bin/env python
"""7장 후보 평가 (7.4.1~7.4.3) — 9장 후보 평가기와 공용 골격. v2 (crop manifest 7.2.7 형식).
f = c × v (원래 c). 적용 범위 0.25 ≤ c < u_cmp(0.8); c ≥ u_cmp 는 자동 유지. τ_cmp = Val 에서 Fire·Smoke ΔR 각각 ≤ 1.0%p 만족 중 FP 최소
(동률: ΔR 합 최소 → 낮은 τ). 유지 집합에 대해 TP·FP 재-matching(greedy conf desc, IoU 0.5, 동일 클래스).
사용:
  python verify7/fuse_eval.py --ckpt runs/verify7/ckpt/WAE-YOLO_seed0_EffNetB0_crop2_Full_0925_v1.pt \
     [--manifest_dir runs/verify/manifest] [--crop_root runs/verify7/crops] [--lbl_dir data/DFire/train/labels] [--val_list data/lists/dfire_g2_val.txt] \
     [--img_root data/DFire/train/images] [--u_cmp 0.8] [--out_dir runs/verify7/fuse] [--device cuda:0] [--limit_tau N]
출력: <out_dir>/<ckpt stem>/{result.json, per_det.csv, tau_sweep.csv}

ASSUMPTIONS: A9 τ 후보 = band 내 관측 f 전부 + 0 (7.4.3 원문 확인) / A10 재-matching 규칙 = match_fp_type.py 와 동일(동일 클래스·IoU≥0.5·conf desc, tie detection_id)
  → 기준(τ=0) 재-matching TP 가 counts.json n_TP 와 일치해야 함. 불일치 시 중단(규칙 차이).
"""
import argparse, json, os, sys, time, hashlib
import numpy as np, pandas as pd, torch
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CropDS, build_model, find_image, parse_bbox, load_crop_manifest, count_params

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', required=True)
ap.add_argument('--manifest_dir', default='runs/verify/manifest'); ap.add_argument('--manifest_tag', default='260917_v1')
ap.add_argument('--crop_root', default='runs/verify7/crops'); ap.add_argument('--lbl_dir', default='data/DFire/train/labels')
ap.add_argument('--val_list', default='data/lists/dfire_g2_val.txt'); ap.add_argument('--img_root', default='data/DFire/train/images')
ap.add_argument('--u_cmp', type=float, default=0.8); ap.add_argument('--c_min', type=float, default=0.25); ap.add_argument('--iou', type=float, default=0.5)
ap.add_argument('--dr_limit', type=float, default=1.0, help='%p'); ap.add_argument('--out_dir', default='runs/verify7/fuse')
ap.add_argument('--device', default='cuda:0'); ap.add_argument('--bs', type=int, default=128); ap.add_argument('--workers', type=int, default=6)
ap.add_argument('--limit_tau', type=int, default=0, help='개발용: τ 후보 앞 N 개만')
A = ap.parse_args()
CLS = {0: 'Smoke', 1: 'Fire'}   # 문서 37 §3 정본

ck = torch.load(A.ckpt, map_location='cpu', weights_only=False)
det, seed, ratio, cond, backbone = ck['det'], ck['seed'], ck['ratio'], ck['cond'], ck['backbone']
stem = os.path.splitext(os.path.basename(A.ckpt))[0]; out = os.path.join(A.out_dir, stem); os.makedirs(out, exist_ok=True)
mpath = os.path.join(A.manifest_dir, f'detection_manifest_{det}_seed{seed}_validation_{A.manifest_tag}.csv')
m = pd.read_csv(mpath, dtype={'video_id': str, 'event_id': str, 'FP_type': str})
cm = load_crop_manifest(os.path.join(A.crop_root, f'{det}_seed{seed}', f'r{ratio:g}', 'crop_manifest_validation.csv'), cond)
assert set(m.detection_id) == set(cm.detection_id), 'validation crop manifest 와 detection manifest 불일치 (crop_extract 먼저)'
counts = json.load(open(mpath.replace('.csv', '_counts.json')))
m = m.merge(cm[['detection_id', 'crop_path', 'detector_bbox_after_resize']], on='detection_id').sort_values(['image_id', 'detector_confidence', 'detection_id'], ascending=[True, False, True]).reset_index(drop=True)

# 1) v score (전 Val detection, c ≥ 0.25 — 8.6.3 규정과 정합)
dev = torch.device(A.device if torch.cuda.is_available() else 'cpu')
net, _ = build_model(backbone); net.load_state_dict(ck['state']); net.to(dev).eval(); n_params = count_params(net)
cm2 = cm.set_index('detection_id').loc[m.detection_id].reset_index()
dl = torch.utils.data.DataLoader(CropDS(cm2, cond), batch_size=A.bs, shuffle=False, num_workers=A.workers)
vs = []
with torch.no_grad():
    for x, _, _ in dl:
        vs.append(torch.sigmoid(net(x.to(dev)).squeeze(1)).cpu().numpy())
m['c'] = m.detector_confidence.values; m['v'] = np.concatenate(vs); m['f'] = m.c * m.v
m['in_band'] = (m.c >= A.c_min) & (m.c < A.u_cmp)
m['cls'] = m.pred_class; m['box'] = m.bbox.map(parse_bbox)

# 2) GT (Val 전체 3,445장 — recall 분모)
val_ids = [os.path.splitext(os.path.basename(l.strip()))[0] for l in open(A.val_list) if l.strip()]
sizes = dict(zip(m.image_id, zip(m.image_width, m.image_height)))
gt = {}; ngt = {'Fire': 0, 'Smoke': 0}
for iid in val_ids:
    lp = os.path.join(A.lbl_dir, iid + '.txt'); boxes = []
    if os.path.exists(lp) and os.path.getsize(lp):
        if iid in sizes: W, H = sizes[iid]
        else:
            with Image.open(find_image(A.img_root, iid)) as im: W, H = im.size
        for ln in open(lp):
            p = ln.split()
            if len(p) < 5: continue
            c, cx, cy, w, h = int(p[0]), *map(float, p[1:5])
            boxes.append((CLS[c], [(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])); ngt[CLS[c]] += 1
    gt[iid] = boxes
assert len(val_ids) == 3445, f'val list {len(val_ids)}'

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)

img_groups = {iid: g.index.values for iid, g in m.groupby('image_id', sort=False)}
CLS_ARR, BOX_ARR = m.cls.values, list(m.box)
def match_image(iid, idx, keep):
    """greedy: conf desc(정렬 완료) → 미매칭 동일클래스 GT IoU≥thr → TP. return (tp_fire, tp_smoke, fp, tp_flags)"""
    used = [False] * len(gt.get(iid, [])); res = {'Fire': 0, 'Smoke': 0}; fp = 0; flags = {}
    for i in idx:
        if not keep[i]: continue
        cls, box = CLS_ARR[i], BOX_ARR[i]; best, bj = 0.0, -1
        for j, (gc, gb) in enumerate(gt.get(iid, [])):
            if used[j] or gc != cls: continue
            o = iou(box, gb)
            if o > best: best, bj = o, j
        if bj >= 0 and best >= A.iou: used[bj] = True; res[cls] += 1; flags[i] = 'TP'
        else: fp += 1; flags[i] = 'FP'
    return res['Fire'], res['Smoke'], fp, flags

def evaluate(keep, want_flags=False):
    tf = ts = fp = 0; flags = {}
    for iid, idx in img_groups.items():
        a, b, c, fl = match_image(iid, idx, keep); tf += a; ts += b; fp += c
        if want_flags: flags.update(fl)
    return tf, ts, fp, flags

keep0 = np.ones(len(m), bool); tf0, ts0, fp0, fl0 = evaluate(keep0, True)
assert tf0 + ts0 == counts['n_TP'] and fp0 == counts['n_FP'], f'재-matching 기준 불일치: TP {tf0+ts0} vs counts {counts["n_TP"]}, FP {fp0} vs {counts["n_FP"]} (A10)'
R0 = {'Fire': tf0 / ngt['Fire'], 'Smoke': ts0 / ngt['Smoke']}
print(f'{stem}: val det {len(m)} band {int(m.in_band.sum())} | 기준 TP {tf0+ts0} FP {fp0} (counts 일치) | GT Fire {ngt["Fire"]} Smoke {ngt["Smoke"]} | R0 Fire {R0["Fire"]:.4f} Smoke {R0["Smoke"]:.4f}', flush=True)

# 3) τ sweep (A9) — band 밖은 항상 유지
band_idx = np.where(m.in_band.values)[0]; fb = m.f.values
taus = np.unique(np.concatenate([[0.0], fb[band_idx]]))
if A.limit_tau: taus = taus[:A.limit_tau]
band_imgs = set(m.image_id.values[band_idx]); base_img = {iid: match_image(iid, idx, keep0)[:3] for iid, idx in img_groups.items() if iid not in band_imgs}
bt = sum(v[0] for v in base_img.values()), sum(v[1] for v in base_img.values()), sum(v[2] for v in base_img.values())
rows = []; t0 = time.time()
for tau in taus:
    keep = keep0.copy(); keep[band_idx] = fb[band_idx] >= tau
    tf, ts, fp = bt
    for iid in band_imgs:
        a, b, c, _ = match_image(iid, img_groups[iid], keep); tf += a; ts += b; fp += c
    dRf, dRs = (R0['Fire'] - tf / ngt['Fire']) * 100, (R0['Smoke'] - ts / ngt['Smoke']) * 100
    rows.append(dict(tau=float(tau), tp_fire=tf, tp_smoke=ts, fp=fp, dR_fire_pp=dRf, dR_smoke_pp=dRs, n_removed=int((~keep).sum()), feasible=bool(dRf <= A.dr_limit and dRs <= A.dr_limit)))
sw = pd.DataFrame(rows); sw.to_csv(os.path.join(out, 'tau_sweep.csv'), index=False)
feas = sw[sw.feasible]
if feas.empty:   # τ=0(무필터) 는 항상 feasible 이므로 여기 오면 규칙 오류
    raise SystemExit('feasible τ 없음 — τ=0 도 불합격? 입력 점검')
sel = feas.assign(dRsum=lambda d: d.dR_fire_pp + d.dR_smoke_pp).sort_values(['fp', 'dRsum', 'tau'], ascending=[True, True, True]).iloc[0]
keep = keep0.copy(); keep[band_idx] = fb[band_idx] >= sel.tau; tf, ts, fp, fl = evaluate(keep, True)
m['kept'] = keep; m['TP_FP_default'] = m.index.map(fl0); m['TP_FP_after'] = m.index.map(lambda i: fl.get(i, 'REMOVED'))
m[['detection_id', 'image_id', 'pred_class', 'c', 'v', 'f', 'in_band', 'kept', 'TP_FP_default', 'TP_FP_after', 'FP_type']].to_csv(os.path.join(out, 'per_det.csv'), index=False)
res = dict(ckpt=A.ckpt, ckpt_md5=hashlib.md5(open(A.ckpt, 'rb').read()).hexdigest(), detector=det, seed=seed, backbone=backbone, ratio=ratio, cond=cond, n_params=n_params, ckpt_epoch=ck.get('epoch'), ckpt_val_loss=ck.get('val_loss'),
           val_manifest=mpath, u_cmp=A.u_cmp, c_min=A.c_min, match_iou=A.iou, dr_limit_pp=A.dr_limit, n_val_images=len(val_ids), n_gt=ngt,
           n_det=int(len(m)), n_band=int(len(band_idx)), n_tau_candidates=int(len(taus)), n_feasible=int(len(feas)),
           base=dict(tp_fire=tf0, tp_smoke=ts0, fp=fp0, R_fire=R0['Fire'], R_smoke=R0['Smoke']),
           tau_cmp=float(sel.tau), after=dict(tp_fire=int(tf), tp_smoke=int(ts), fp=int(fp), R_fire=tf / ngt['Fire'], R_smoke=ts / ngt['Smoke']),
           dR_fire_pp=float(sel.dR_fire_pp), dR_smoke_pp=float(sel.dR_smoke_pp), fp_reduction=int(fp0 - fp), fp_reduction_rate=(fp0 - fp) / fp0,
           n_removed=int((~keep).sum()), n_removed_tp=int(((~keep) & (m.TP_FP_default == 'TP')).sum()), sweep_sec=round(time.time() - t0, 1), date=time.strftime('%Y-%m-%dT%H:%M:%S'))
json.dump(res, open(os.path.join(out, 'result.json'), 'w'), indent=1)
print(f"τ_cmp {res['tau_cmp']:.4f} | FP {fp0} → {fp} ({res['fp_reduction_rate']*100:.1f}%) | ΔR Fire {res['dR_fire_pp']:+.3f}pp Smoke {res['dR_smoke_pp']:+.3f}pp | removed {res['n_removed']} (TP {res['n_removed_tp']}) | feasible {len(feas)}/{len(taus)} | -> {out}")
