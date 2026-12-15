#!/usr/bin/env python3
"""Evaluation harness for Wildfire WAAM v2.

Writes a single per-box parquet file for each run/eval-set:
  runs/detect/runs/<RUN_ID>/eval/<EVAL_SET>/per_box.parquet

The matching logic is class-aware. Cross-class overlaps are recorded for
diagnostics but never counted as true positives.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from PIL import Image
from ultralytics import YOLO


NAMES = {0: "fire", 1: "smoke"}
import os as _os
if _os.environ.get("EVAL_NAMES"):  # 예: EVAL_NAMES="smoke,fire" (모델의 학습 관례)
    NAMES = {i: n.strip() for i, n in enumerate(_os.environ["EVAL_NAMES"].split(","))}
GT_CLASS_MAP = None
if _os.environ.get("EVAL_GT_CLASS_MAP"):  # 예: "0:1,1:0" — GT 인덱스를 모델 인덱스 공간으로 리맵
    GT_CLASS_MAP = {int(a): int(b) for a, b in (kv.split(":") for kv in _os.environ["EVAL_GT_CLASS_MAP"].split(","))}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PARQUET_COLUMNS = [
    "run_id",
    "eval_set",
    "dataset",
    "image_path",
    "image_file",
    "scene_category",
    "scene_category_source",
    "conf_threshold",
    "iou_threshold",
    "imgsz",
    "batch",
    "row_type",
    "pred_idx",
    "pred_cls",
    "pred_class_name",
    "pred_conf",
    "pred_x1",
    "pred_y1",
    "pred_x2",
    "pred_y2",
    "gt_idx",
    "gt_cls",
    "gt_class_name",
    "match_iou",
    "best_any_iou",
    "best_any_gt_cls",
    "cross_class",
    "is_tp",
    "is_fp",
    "is_fn",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--eval-set", required=True)
    parser.add_argument("--dataset", choices=["dfire", "fasdd", "places365"], required=True)
    parser.add_argument("--data", help="YOLO data yaml for dfire/fasdd")
    parser.add_argument("--places-dir", help="Places365 val_256 directory")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--limit", type=int, default=0, help="Limit images for smoke tests")
    parser.add_argument("--predict-chunk-size", type=int, default=256)
    return parser.parse_args()


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_split_images(data_yaml: Path, dataset: str) -> tuple[list[Path], list[dict[str, Any]]]:
    data = load_yaml(data_yaml)
    root = Path(data["path"]).expanduser()
    val = data["val"]
    if dataset == "fasdd":
        list_path = Path(val)
        if not list_path.is_absolute():
            list_path = root / list_path
        images = [Path(line.strip()) for line in list_path.read_text().splitlines() if line.strip()]
        return images, []

    image_dir = Path(val)
    if not image_dir.is_absolute():
        image_dir = root / image_dir
    candidates = sorted(p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    valid_images: list[Path] = []
    excluded: list[dict[str, Any]] = []
    for image_path in candidates:
        label_path = label_path_for(image_path)
        bad_values = invalid_label_values(label_path)
        if bad_values:
            excluded.append({"image": str(image_path), "reason": "non_normalized_or_oob", "values": bad_values})
            continue
        valid_images.append(image_path)
    return valid_images, excluded


def resolve_places_images(places_dir: Path) -> list[Path]:
    return sorted(p for p in places_dir.expanduser().rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def label_path_for(image_path: Path) -> Path:
    parts = list(image_path.parts)
    if "images" in parts:
        idx = len(parts) - 1 - parts[::-1].index("images")
        parts[idx] = "labels"
        return Path(*parts).with_suffix(".txt")
    return image_path.with_suffix(".txt")


def invalid_label_values(label_path: Path, upper_tolerance: float = 0.01) -> list[float]:
    if not label_path.exists():
        return []
    bad: list[float] = []
    for line in label_path.read_text(errors="ignore").splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) < 5:
            bad.append(float("nan"))
            continue
        try:
            vals = [float(x) for x in fields[1:5]]
        except ValueError:
            bad.append(float("nan"))
            continue
        for val in vals:
            if val < 0.0 or val > 1.0 + upper_tolerance:
                bad.append(val)
    return bad


def image_size(image_path: Path) -> tuple[int, int]:
    with Image.open(image_path) as im:
        return im.size


def load_gt(image_path: Path) -> list[dict[str, Any]]:
    label_path = label_path_for(image_path)
    if not label_path.exists():
        return []
    width, height = image_size(image_path)
    gts: list[dict[str, Any]] = []
    for gt_idx, line in enumerate(label_path.read_text(errors="ignore").splitlines()):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) < 5:
            continue
        cls = int(float(fields[0]))
        cx, cy, bw, bh = [float(x) for x in fields[1:5]]
        x1 = (cx - bw / 2.0) * width
        y1 = (cy - bh / 2.0) * height
        x2 = (cx + bw / 2.0) * width
        y2 = (cy + bh / 2.0) * height
        gts.append({"gt_idx": gt_idx, "gt_cls": cls, "gt_xyxy": [x1, y1, x2, y2]})
    return gts


def iou_xyxy(a: list[float], b: list[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return 0.0 if denom <= 0 else inter / denom


def places_scene_category(image_path: Path) -> tuple[str, str]:
    # Places365 val_256 is flat in this server copy and filenames do not encode
    # the scene label, so no reliable category can be recovered from the path.
    return "unknown_flat_val_256", "none_flat_filename"


def match_predictions(
    image_path: Path,
    preds: list[dict[str, Any]],
    gts: list[dict[str, Any]],
    args: argparse.Namespace,
    dataset: str,
) -> list[dict[str, Any]]:
    if GT_CLASS_MAP:
        for gt in gts:
            gt["gt_cls"] = GT_CLASS_MAP.get(gt["gt_cls"], gt["gt_cls"])
    rows: list[dict[str, Any]] = []
    matched_gt: set[int] = set()
    preds_sorted = sorted(preds, key=lambda p: p["pred_conf"], reverse=True)
    scene_category, scene_source = ("", "")
    if dataset == "places365":
        scene_category, scene_source = places_scene_category(image_path)

    for pred_idx, pred in enumerate(preds_sorted):
        best_same = (-1.0, None)
        best_any = (-1.0, None)
        for gt in gts:
            score = iou_xyxy(pred["pred_xyxy"], gt["gt_xyxy"])
            if score > best_any[0]:
                best_any = (score, gt)
            if gt["gt_cls"] == pred["pred_cls"] and gt["gt_idx"] not in matched_gt and score > best_same[0]:
                best_same = (score, gt)

        is_tp = best_same[1] is not None and best_same[0] >= args.iou
        matched = best_same[1] if is_tp else None
        if matched is not None:
            matched_gt.add(matched["gt_idx"])

        best_any_gt = best_any[1]
        cross_class = (
            not is_tp
            and best_any_gt is not None
            and best_any[0] >= args.iou
            and best_any_gt["gt_cls"] != pred["pred_cls"]
        )
        row = base_row(image_path, args, dataset, scene_category, scene_source)
        row.update(
            {
                "row_type": "pred",
                "pred_idx": pred_idx,
                "pred_cls": pred["pred_cls"],
                "pred_class_name": NAMES.get(pred["pred_cls"], str(pred["pred_cls"])),
                "pred_conf": pred["pred_conf"],
                "pred_x1": pred["pred_xyxy"][0],
                "pred_y1": pred["pred_xyxy"][1],
                "pred_x2": pred["pred_xyxy"][2],
                "pred_y2": pred["pred_xyxy"][3],
                "gt_idx": matched["gt_idx"] if matched else None,
                "gt_cls": matched["gt_cls"] if matched else None,
                "gt_class_name": NAMES.get(matched["gt_cls"], str(matched["gt_cls"])) if matched else None,
                "match_iou": best_same[0] if best_same[0] >= 0 else 0.0,
                "best_any_iou": best_any[0] if best_any[0] >= 0 else 0.0,
                "best_any_gt_cls": best_any_gt["gt_cls"] if best_any_gt else None,
                "cross_class": cross_class,
                "is_tp": is_tp,
                "is_fp": not is_tp,
                "is_fn": False,
            }
        )
        rows.append(row)

    for gt in gts:
        if gt["gt_idx"] in matched_gt:
            continue
        fn_best_any = 0.0
        for pred in preds_sorted:
            score = iou_xyxy(pred["pred_xyxy"], gt["gt_xyxy"])
            if score > fn_best_any:
                fn_best_any = score
        row = base_row(image_path, args, dataset, scene_category, scene_source)
        row.update(
            {
                "row_type": "fn",
                "pred_idx": None,
                "pred_cls": None,
                "pred_class_name": None,
                "pred_conf": None,
                "pred_x1": None,
                "pred_y1": None,
                "pred_x2": None,
                "pred_y2": None,
                "gt_idx": gt["gt_idx"],
                "gt_cls": gt["gt_cls"],
                "gt_class_name": NAMES.get(gt["gt_cls"], str(gt["gt_cls"])),
                "match_iou": 0.0,
                "best_any_iou": fn_best_any,
                "best_any_gt_cls": None,
                "cross_class": False,
                "is_tp": False,
                "is_fp": False,
                "is_fn": True,
            }
        )
        rows.append(row)
    return rows


def base_row(
    image_path: Path,
    args: argparse.Namespace,
    dataset: str,
    scene_category: str,
    scene_source: str,
) -> dict[str, Any]:
    return {
        "run_id": args.run_id,
        "eval_set": args.eval_set,
        "dataset": dataset,
        "image_path": str(image_path),
        "image_file": image_path.name,
        "scene_category": scene_category,
        "scene_category_source": scene_source,
        "conf_threshold": args.conf,
        "iou_threshold": args.iou,
        "imgsz": args.imgsz,
        "batch": args.batch,
    }


def summarize(rows: list[dict[str, Any]], images: list[Path], excluded: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    pred_rows = [r for r in rows if r["row_type"] == "pred"]
    tp = sum(1 for r in pred_rows if r["is_tp"])
    fp = sum(1 for r in pred_rows if r["is_fp"])
    fn = sum(1 for r in rows if r["is_fn"])
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if recall is not None and precision + recall else None
    class_fp = Counter(r["pred_class_name"] for r in pred_rows if r["is_fp"])
    class_tp = Counter(r["pred_class_name"] for r in pred_rows if r["is_tp"])
    class_fn = Counter(r["gt_class_name"] for r in rows if r["is_fn"])
    high_conf_fp = [r for r in pred_rows if r["is_fp"] and r["pred_conf"] is not None and r["pred_conf"] >= 0.7]
    scene_fp = Counter(r["scene_category"] for r in pred_rows if r["is_fp"])
    bins = Counter()
    for r in pred_rows:
        conf = r["pred_conf"]
        if conf is None:
            continue
        bucket = min(9, int(math.floor(conf * 10)))
        bins[f"{bucket / 10:.1f}-{(bucket + 1) / 10:.1f}"] += 1
    return {
        "run_id": args.run_id,
        "eval_set": args.eval_set,
        "dataset": args.dataset,
        "weights": args.weights,
        "n_images": len(images),
        "n_excluded_images": len(excluded),
        "excluded_images": excluded,
        "conf_threshold": args.conf,
        "iou_threshold": args.iou,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fp_conf_ge_0_7": len(high_conf_fp),
        "fp_by_class": dict(class_fp),
        "tp_by_class": dict(class_tp),
        "fn_by_class": dict(class_fn),
        "fp_by_scene_category_top20": dict(scene_fp.most_common(20)),
        "conf_distribution_all_predictions": dict(sorted(bins.items())),
    }


def main() -> None:
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    if args.dataset == "places365":
        if not args.places_dir:
            raise SystemExit("--places-dir required for places365")
        images = resolve_places_images(Path(args.places_dir))
        excluded: list[dict[str, Any]] = []
    else:
        if not args.data:
            raise SystemExit("--data required for dfire/fasdd")
        images, excluded = resolve_split_images(Path(args.data), args.dataset)

    if args.limit:
        images = images[: args.limit]

    out_dir = project_root / "runs" / "detect" / "runs" / args.run_id / "eval" / args.eval_set
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / "per_box.parquet"
    summary_path = out_dir / "summary.json"

    gt_by_image = {str(p): ([] if args.dataset == "places365" else load_gt(p)) for p in images}
    model = YOLO(args.weights)
    rows: list[dict[str, Any]] = []

    image_strings = [str(p) for p in images]
    for start in range(0, len(image_strings), args.predict_chunk_size):
        chunk = image_strings[start : start + args.predict_chunk_size]
        for result in model.predict(
            source=chunk,
            imgsz=args.imgsz,
            batch=args.batch,
            conf=args.conf,
            device=args.device,
            verbose=False,
            stream=True,
        ):
            image_path = Path(result.path)
            preds: list[dict[str, Any]] = []
            if result.boxes is not None and len(result.boxes):
                xyxy = result.boxes.xyxy.detach().cpu().numpy()
                confs = result.boxes.conf.detach().cpu().numpy()
                clss = result.boxes.cls.detach().cpu().numpy()
                for box, conf, cls in zip(xyxy, confs, clss):
                    preds.append({"pred_xyxy": [float(x) for x in box], "pred_conf": float(conf), "pred_cls": int(cls)})
            rows.extend(match_predictions(image_path, preds, gt_by_image.get(str(image_path), []), args, args.dataset))

    df = pd.DataFrame(rows, columns=PARQUET_COLUMNS)
    df.to_parquet(parquet_path, index=False)
    summary = summarize(rows, images, excluded, args)
    summary["per_box_parquet"] = str(parquet_path)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
