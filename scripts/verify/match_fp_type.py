#!/usr/bin/env python
"""
match_fp_type.py — 지시서 6.2.2 TP/FP 판정 · 6.2.3 FP 유형 · 6.3 manifest(22 필드) · 6.4.1 수량 검증
(0916 개정판 + 0917 6장 체크리스트 Day 2~4 규칙)

규칙 (변경 금지)
  - 이미지 내 detection 을 confidence 내림차순, 동률이면 detection_id 순으로 처리 (processing_order)
  - TP: 같은 클래스 · 미연결 GT 중 IoU 최대가 >= 0.50 → 1:1 연결
  - FP 유형 우선순위: Duplicate(같은 클래스 IoU>=0.5, GT 이미 연결) → Class-confusion(다른 클래스 IoU>=0.5)
                     → Localization(같은 클래스 교집합>0, max IoU<0.5) → Background
  - TP 의 FP_type 은 빈 값. verifier_label = 1(TP) / 0(FP)
  - 결과가 마음에 들지 않아도 detection·label 을 바꾸지 않는다.

입력: infer_dets.py 의 raw CSV + D-Fire YOLO 라벨 디렉터리(class cx cy w h, 정규화)
출력: detection_manifest_<det>_seed<s>_<split>_<date>_v<n>.csv (22 필드)
      + *_review.csv (판정 경계 사례, 6장 체크리스트 Day 3) + *_counts.json (6.4.1)

예)
  python scripts/verify/match_fp_type.py \
    --raw runs/verify/manifest/raw/raw_dets_WAE-YOLO_seed1_train_260918.csv \
    --lbl_dir data/DFire/labels/train --split train \
    --detector WAE-YOLO --seed 1 --ckpt_id waam_dfireF1n3c3600_s1/best.pt \
    --out_dir runs/verify/manifest --version 1
"""
import argparse, csv, datetime as dt, json, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

FIELDS = [  # 6.3.1 필수 22 필드 — 순서 고정
    "source_dataset", "split", "image_id", "video_id", "event_id", "image_width", "image_height",
    "detector", "detector_seed", "training_condition", "checkpoint_id",
    "detection_id", "processing_order", "bbox", "pred_class", "detector_confidence",
    "matched_gt_id", "matched_gt_class", "max_IoU", "TP_FP", "FP_type",
    "verifier_label",
]
FP_TYPES = ["Background", "Class-confusion", "Localization", "Duplicate"]


def parse_class_map(s):  # "0:Smoke,1:Fire" (D-Fire 정본 매핑, 문서 15)
    return {int(k): v for k, v in (kv.split(":") for kv in s.split(","))}


def load_gt(lbl_path, w, h, image_id):
    """YOLO txt → [(gt_id, cls, x1, y1, x2, y2)]. 라벨 파일이 없거나 비면 GT 없음(전부 negative 이미지)."""
    out = []
    if not lbl_path.exists():
        return out
    for i, line in enumerate(lbl_path.read_text().strip().splitlines()):
        p = line.split()
        if len(p) < 5:
            continue
        c, cx, cy, bw, bh = int(float(p[0])), *map(float, p[1:5])
        out.append((f"{image_id}_g{i:03d}", c,
                    (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return out


def iou_matrix(det, gt):
    """det: (n,4) gt: (m,4) xyxy → (n,m) IoU. 반올림 없음."""
    if len(det) == 0 or len(gt) == 0:
        return np.zeros((len(det), len(gt)))
    d, g = np.asarray(det, float), np.asarray(gt, float)
    ix1 = np.maximum(d[:, None, 0], g[None, :, 0]); iy1 = np.maximum(d[:, None, 1], g[None, :, 1])
    ix2 = np.minimum(d[:, None, 2], g[None, :, 2]); iy2 = np.minimum(d[:, None, 3], g[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    ad = (d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1]); ag = (g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1])
    return inter / np.maximum(ad[:, None] + ag[None, :] - inter, 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--lbl_dir", required=True)
    ap.add_argument("--split", required=True, choices=["train", "validation"])
    ap.add_argument("--detector", required=True, choices=["YOLOv8n", "WAE-YOLO"])
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--ckpt_id", required=True, help="예: waam_dfireF1n3c3600_s1/best.pt")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--version", type=int, default=1)
    ap.add_argument("--date", default=dt.date.today().strftime("%y%m%d"))
    ap.add_argument("--iou_thr", type=float, default=0.50)
    ap.add_argument("--conf_min", type=float, default=0.25)
    ap.add_argument("--class_map", default="0:Smoke,1:Fire", help="D-Fire 라벨 인덱스 → 클래스명")
    ap.add_argument("--source_dataset", default="D-Fire")
    a = ap.parse_args()

    cmap = parse_class_map(a.class_map)
    lbl_dir = Path(a.lbl_dir).expanduser()
    out_dir = Path(a.out_dir).expanduser(); out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"detection_manifest_{a.detector}_seed{a.seed}_{a.split}_{a.date}_v{a.version}"
    out_csv, out_rev, out_cnt = (out_dir / f"{stem}{s}" for s in (".csv", "_review.csv", "_counts.json"))
    if out_csv.exists():
        sys.exit(f"이미 존재: {out_csv} — 버전을 올리고(--version) 수정 사유·전후값·날짜를 counts.json 'change_log' 에 남길 것.")

    raw = pd.read_csv(a.raw, dtype={"image_id": str})
    n_raw = len(raw)
    dropped = int((raw["conf"] < a.conf_min).sum())
    raw = raw[raw["conf"] >= a.conf_min].copy()
    # detection_id: detector + seed + split + image_id + 이미지 내 detection 순서 (체크리스트 Day 2-A)
    tag = f"{a.detector}_s{a.seed}_{a.split}"
    raw["detection_id"] = [f"{tag}_{iid}_d{k:03d}" for iid, k in zip(raw["image_id"], raw["det_idx"])]
    assert raw["detection_id"].is_unique, "detection_id 중복 — raw CSV 의 det_idx 확인"

    rows, review = [], []
    gt_tp_count = Counter()          # 6.4.1: GT 하나에 TP 둘 이상 금지
    n_gt_total = 0
    for image_id, g in raw.groupby("image_id", sort=True):
        g = g.sort_values(["conf", "detection_id"], ascending=[False, True], kind="mergesort")
        w, h = int(g["image_width"].iloc[0]), int(g["image_height"].iloc[0])
        gts = load_gt(lbl_dir / f"{image_id}.txt", w, h, image_id)
        n_gt_total += len(gts)
        gt_cls = np.array([t[1] for t in gts]) if gts else np.zeros(0, int)
        det_xyxy = g[["x1", "y1", "x2", "y2"]].to_numpy(float)
        M = iou_matrix(det_xyxy, [t[2:] for t in gts])
        used = np.zeros(len(gts), bool)

        for order, (idx, r) in enumerate(g.iterrows(), start=1):
            i = order - 1
            c = int(r["pred_cls"]); ious = M[i] if len(gts) else np.zeros(0)
            same = (gt_cls == c); other = ~same
            tp_fp, fp_type, mg, mgc, miou, rev = "FP", "", "", "", 0.0, ""

            cand = np.where(same & ~used & (ious >= a.iou_thr))[0]
            if cand.size:                                        # TP
                j = cand[np.argmax(ious[cand])]
                used[j] = True; gt_tp_count[gts[j][0]] += 1
                tp_fp, mg, mgc, miou = "TP", gts[j][0], cmap[gts[j][1]], float(ious[j])
            else:
                dup = np.where(same & used & (ious >= a.iou_thr))[0]
                cc = np.where(other & (ious >= a.iou_thr))[0]
                loc = np.where(same & (ious > 0))[0]
                if dup.size:                                     # Duplicate
                    j = dup[np.argmax(ious[dup])]; fp_type = "Duplicate"
                    if cc.size: rev = "Duplicate 이면서 다른 클래스 GT IoU>=thr 도 존재"
                elif cc.size:                                    # Class-confusion
                    j = cc[np.argmax(ious[cc])]; fp_type = "Class-confusion"
                    if loc.size: rev = "Class-confusion 이면서 같은 클래스 GT 교집합도 존재"
                elif loc.size:                                   # Localization
                    j = loc[np.argmax(ious[loc])]; fp_type = "Localization"
                else:                                            # Background
                    j = None; fp_type = "Background"
                    if len(gts) and ious.max() > 0:
                        rev = f"Background 이나 다른 클래스 GT 와 0<IoU<thr ({ious.max():.4f})"
                if j is not None:
                    mg, mgc, miou = gts[j][0], cmap[gts[j][1]], float(ious[j])
                elif len(gts):
                    miou = float(ious.max())
            if order > 1 and r["conf"] == g["conf"].iloc[order - 2]:
                rev = (rev + "; " if rev else "") + "confidence 동률 → detection_id 순 처리"

            rows.append({
                "source_dataset": a.source_dataset, "split": a.split, "image_id": image_id,
                "video_id": "", "event_id": "", "image_width": w, "image_height": h,
                "detector": a.detector, "detector_seed": a.seed, "training_condition": "HN3600",
                "checkpoint_id": a.ckpt_id,
                "detection_id": r["detection_id"], "processing_order": order,
                "bbox": f"[{r['x1']!r},{r['y1']!r},{r['x2']!r},{r['y2']!r}]",
                "pred_class": cmap[c], "detector_confidence": repr(float(r["conf"])),
                "matched_gt_id": mg, "matched_gt_class": mgc, "max_IoU": repr(miou),
                "TP_FP": tp_fp, "FP_type": fp_type, "verifier_label": 1 if tp_fp == "TP" else 0,
            })
            if rev:
                review.append({"detection_id": r["detection_id"], "image_id": image_id, "TP_FP": tp_fp,
                               "FP_type": fp_type, "pred_class": cmap[c], "max_IoU": repr(miou), "reason": rev})

    man = pd.DataFrame(rows, columns=FIELDS)
    man.to_csv(out_csv, index=False, quoting=csv.QUOTE_MINIMAL)
    pd.DataFrame(review, columns=["detection_id", "image_id", "TP_FP", "FP_type", "pred_class", "max_IoU", "reason"]).to_csv(out_rev, index=False)

    # ---- 6.4.1 수량 검증 ------------------------------------------------------------------
    n_det, n_tp = len(man), int((man["TP_FP"] == "TP").sum()); n_fp = n_det - n_tp
    by_type = {t: int((man["FP_type"] == t).sum()) for t in FP_TYPES}
    by_cls = {f"{cl}_{lab}": int(((man["pred_class"] == cl) & (man["TP_FP"] == lab)).sum())
              for cl in sorted(set(cmap.values())) for lab in ("TP", "FP")}
    checks = {
        "det_eq_tp_plus_fp": n_det == n_tp + n_fp,
        "fp_eq_sum_types": n_fp == sum(by_type.values()),
        "tp_fp_type_empty": bool((man.loc[man.TP_FP == "TP", "FP_type"] == "").all()),
        "fp_has_one_type": bool(man.loc[man.TP_FP == "FP", "FP_type"].isin(FP_TYPES).all()),
        "tp_label_1": bool((man.loc[man.TP_FP == "TP", "verifier_label"] == 1).all()),
        "fp_label_0": bool((man.loc[man.TP_FP == "FP", "verifier_label"] == 0).all()),
        "detection_id_unique": bool(man["detection_id"].is_unique),
        "conf_ge_min": bool((man["detector_confidence"].astype(float) >= a.conf_min).all()),
        "gt_single_tp": max(gt_tp_count.values(), default=0) <= 1,
        "raw_count_matches": n_det == n_raw - dropped,
    }
    counts = {
        "step": "6.4.1", "date": dt.datetime.now().isoformat(timespec="seconds"),
        "manifest": str(out_csv), "raw": a.raw, "detector": a.detector, "detector_seed": a.seed, "split": a.split,
        "checkpoint_id": a.ckpt_id,
        "settings": {"conf_min": a.conf_min, "match_iou": a.iou_thr, "order": "confidence desc, tie → detection_id",
                     "class_map": cmap},
        "n_images_with_det": int(man["image_id"].nunique()), "n_gt_boxes_in_images_with_det": n_gt_total,
        "n_raw": n_raw, "n_dropped_below_conf": dropped,
        "n_det": n_det, "n_TP": n_tp, "n_FP": n_fp, "FP_by_type": by_type, "by_class": by_cls,
        "n_review": len(review), "checks": checks, "all_pass": all(checks.values()),
        "change_log": [],
    }
    out_cnt.write_text(json.dumps(counts, ensure_ascii=False, indent=2))
    print(json.dumps({k: counts[k] for k in ["n_det", "n_TP", "n_FP", "FP_by_type", "by_class", "n_review", "all_pass"]},
                     ensure_ascii=False))
    if not counts["all_pass"]:
        print("FAIL:", [k for k, v in checks.items() if not v]); sys.exit(1)
    print("OK", out_csv)


if __name__ == "__main__":
    main()
