#!/usr/bin/env python
"""7장 crop 추출 (7.2.1~7.2.7). 6장 detection manifest → 배율 r 공통 crop 224 jpg + crop manifest(7.2.7 14필드, 입력조건별 3행/detection) + counts.json.
python scripts/verify7/crop_extract.py --manifest <6장 manifest csv> --ratio 2.0 [--img_root data/DFire/train/images] [--out_root runs/verify7/crops] [--limit N]
출력: <out_root>/<det>_seed<s>/r<r>/<split>/<detection_id>.jpg, crop_manifest_<split>.csv, crop_manifest_<split>_counts.json"""
import argparse, json, os, sys, time, hashlib
import numpy as np, pandas as pd, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import parse_bbox, find_image, crop_geom, make_crop, CROP_FIELDS, CONDS, COND_LABEL, COND_FILE, RES

ap = argparse.ArgumentParser()
ap.add_argument('--manifest', required=True); ap.add_argument('--ratio', type=float, required=True)
ap.add_argument('--img_root', default='data/DFire/train/images'); ap.add_argument('--out_root', default='runs/verify7/crops')
ap.add_argument('--limit', type=int, default=0); ap.add_argument('--quality', type=int, default=95)
ap.add_argument('--allow_ext', action='store_true', help='[탐색 E] source_dataset ext:* 허용, image_path 열 사용')
A = ap.parse_args()

m = pd.read_csv(A.manifest, dtype={'video_id': str, 'event_id': str, 'FP_type': str})
assert A.allow_ext or m.source_dataset.eq('D-Fire').all(), 'D-Fire manifest 만 (7.1.1) — 외부 negative 는 --allow_ext (비정본)'
split = m.split.iloc[0]; det = m.detector.iloc[0]; seed = int(m.detector_seed.iloc[0])
assert split in ('train', 'validation') and m.split.nunique() == 1, f'split {m.split.unique()}'
assert (m.detector_confidence >= 0.25).all() and m.detection_id.is_unique
if A.limit: m = m.head(A.limit)
out_dir = os.path.join(A.out_root, f'{det}_seed{seed}', f'r{A.ratio:g}')
img_dir = os.path.join(out_dir, split); os.makedirs(img_dir, exist_ok=True)
J = lambda t, nd=3: json.dumps([round(float(v), nd) for v in t])

rows = []; t0 = time.time(); n_img = 0; small = 0
for image_id, g in m.groupby('image_id', sort=False):
    p = g.image_path.iloc[0] if 'image_path' in g.columns and isinstance(g.image_path.iloc[0], str) and g.image_path.iloc[0] else find_image(A.img_root, image_id); img = cv2.imread(p); n_img += 1
    if img is None: raise RuntimeError(f'decode fail {p}')
    H, W = img.shape[:2]
    assert (W, H) == (int(g.image_width.iloc[0]), int(g.image_height.iloc[0])), f'size mismatch {image_id}'
    for r in g.itertuples():
        geo = crop_geom(parse_bbox(r.bbox), A.ratio, W, H); win = geo['after']
        if (win[2] - win[0]) < 2 or (win[3] - win[1]) < 2: small += 1
        cp = os.path.join(img_dir, f'{r.detection_id}.jpg')
        cv2.imwrite(cp, make_crop(img, win), [cv2.IMWRITE_JPEG_QUALITY, A.quality])
        for cond in CONDS:   # 동일 공통 crop·동일 B̂, 차이는 input_condition 뿐 (7.2.4). masking은 로더에서 적용
            rows.append(dict(crop_id=f'{r.detection_id}_r{A.ratio:.1f}_{COND_FILE[cond]}', detection_id=r.detection_id, detector=det, detector_seed=seed,
                             split=split, crop_ratio=A.ratio, crop_bbox_before_clipping=J(geo['before']), crop_bbox_after_clipping=J(win, 0),
                             detector_bbox_in_crop=J(geo['in_crop']), detector_bbox_after_resize=J(geo['resized']), verifier_input_resolution=f'{RES}x{RES}',
                             input_condition=COND_LABEL[cond], crop_path=cp, verifier_label=int(r.verifier_label),
                             pred_class=r.pred_class, detector_confidence=float(r.detector_confidence), TP_FP=r.TP_FP,
                             FP_type='' if pd.isna(r.FP_type) else r.FP_type, clipped=geo['clipped'], image_id=image_id))
cm = pd.DataFrame(rows, columns=CROP_FIELDS)
mf = os.path.join(out_dir, f'crop_manifest_{split}.csv'); cm.to_csv(mf, index=False)
full = cm[cm.input_condition == 'Full-context']
by = full.groupby(['pred_class', 'TP_FP']).size().to_dict()
counts = dict(step='7.2', date=time.strftime('%Y-%m-%dT%H:%M:%S'), src_manifest=A.manifest, src_md5=hashlib.md5(open(A.manifest, 'rb').read()).hexdigest(),
              detector=det, detector_seed=seed, split=split, crop_ratio=A.ratio, n_det_src=int(len(m)), n_crop_files=int(len(full)), n_manifest_rows=int(len(cm)), n_images=n_img,
              by_group={f'{c}_{t}': int(v) for (c, t), v in by.items()}, n_clipped=int(full.clipped.sum()), clipped_rate=round(float(full.clipped.mean()), 4), n_window_lt2px=small,
              settings=dict(resize=RES, interp='INTER_AREA', jpeg_quality=A.quality, geometry='w_r=r*w,h_r=r*h,center fixed,clip to image,no padding', masking='loader, B_hat in 224 coords, ImageNet channel mean, Resize→Mask→Normalize'),
              checks=dict(n_crop_eq_n_det=len(full) == len(m), rows_eq_3x=len(cm) == 3 * len(m), crop_id_unique=bool(cm.crop_id.is_unique),
                          same_label_across_conditions=bool((cm.groupby('detection_id').verifier_label.nunique() == 1).all()),
                          tp_label_1=bool((full[full.TP_FP == 'TP'].verifier_label == 1).all()), fp_label_0=bool((full[full.TP_FP == 'FP'].verifier_label == 0).all())))
counts['all_pass'] = all(counts['checks'].values())
json.dump(counts, open(os.path.join(out_dir, f'crop_manifest_{split}_counts.json'), 'w'), indent=1, ensure_ascii=False)
print(f"{det} s{seed} {split} r{A.ratio:g}: {len(full)} crops ×3 cond / {n_img} images | groups {counts['by_group']} | clipped {counts['clipped_rate']*100:.1f}% | all_pass {counts['all_pass']} | {time.time()-t0:.0f}s -> {mf}")
