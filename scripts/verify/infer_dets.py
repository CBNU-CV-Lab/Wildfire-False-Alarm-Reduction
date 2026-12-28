#!/usr/bin/env python
"""
infer_dets.py — 지시서 6.2.1 detection 목록 생성 (0916 개정판 + 0917 6장 체크리스트 Day 1)

각 detector-seed의 HN3600 best.pt를 D-Fire Train 또는 Validation에 **1회** 적용해
confidence >= 0.25 인 모든 detection을 반올림 없이 저장한다.
출력: raw detection CSV + 실행 로그 JSON (checkpoint md5, NMS 설정, 버전, 날짜).

예)
  python scripts/verify/infer_dets.py \
    --repo ~/wildfire-waam-v2 \
    --ckpt runs/detect/runs/waam_dfireF1n3c3600_s1/weights/best.pt \
    --img_dir data/DFire/images/train --split train \
    --detector WAE-YOLO --seed 1 --device cpu \
    --out_dir runs/verify/manifest/raw
"""
import argparse, csv, datetime as dt, hashlib, json, os, subprocess, sys, time
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def md5(path, n=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(n), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit(repo):
    try:
        return subprocess.check_output(["git", "-C", repo, "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="wildfire-waam-v2 루트 (WAAM 커스텀 모듈 import용)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--img_dir", help="이미지 디렉터리 (재귀)")
    ap.add_argument("--img_list", help="이미지 경로 목록 txt (yaml 의 train:/val: 값) — img_dir 대신 사용")
    ap.add_argument("--split", required=True, choices=["train", "validation"])
    ap.add_argument("--detector", required=True, choices=["YOLOv8n", "WAE-YOLO"])
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.7, help="NMS IoU (ultralytics 기본 0.7) — 6개 조합 모두 동일하게")
    ap.add_argument("--max_det", type=int, default=300)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--tag", default=dt.date.today().strftime("%y%m%d"))
    a = ap.parse_args()

    repo = str(Path(a.repo).expanduser().resolve())
    sys.path.insert(0, repo)
    # WAAM 커스텀 모듈 등록: eval_harness.py 가 쓰는 import 와 동일해야 best.pt 가 로드된다.
    # (필요 시 아래 줄을 eval_harness.py 의 import 문으로 교체)
    try:
        import waam  # noqa: F401
    except ImportError:
        pass
    import torch
    import ultralytics
    from ultralytics import YOLO

    ckpt = str(Path(a.ckpt).expanduser().resolve())
    if a.img_list:
        img_src = Path(a.img_list).expanduser().resolve()
        imgs = [Path(l.strip()) for l in img_src.read_text().splitlines() if l.strip() and not l.startswith("#")]
        imgs = sorted(p if p.is_absolute() else (img_src.parent / p) for p in imgs)
        missing = [p for p in imgs if not p.exists()]
        if missing:
            sys.exit(f"리스트의 이미지 {len(missing)}개 없음, 예: {missing[0]}")
    elif a.img_dir:
        img_src = Path(a.img_dir).expanduser().resolve()
        imgs = sorted(p for p in img_src.rglob("*") if p.suffix.lower() in IMG_EXT)
    else:
        sys.exit("--img_list 또는 --img_dir 필요")
    if not imgs:
        sys.exit(f"이미지 없음: {img_src}")
    img_dir = img_src

    out_dir = Path(a.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"raw_dets_{a.detector}_seed{a.seed}_{a.split}_{a.tag}"
    out_csv = out_dir / f"{stem}.csv"
    out_log = out_dir / f"{stem}.log.json"
    if out_csv.exists():
        sys.exit(f"이미 존재: {out_csv} — 6.2.1 '1회 적용' 원칙. 재실행하려면 파일을 옮기고 사유를 로그에 남길 것.")

    model = YOLO(ckpt)
    t0 = time.time()
    n_det, n_img, cls_cnt = 0, 0, {}
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "image_path", "image_width", "image_height",
                    "det_idx", "x1", "y1", "x2", "y2", "pred_cls", "conf"])
        for i in range(0, len(imgs), a.batch):
            chunk = [str(p) for p in imgs[i:i + a.batch]]
            for r in model.predict(source=chunk, conf=a.conf, iou=a.iou, imgsz=a.imgsz,
                                   max_det=a.max_det, device=a.device, verbose=False, stream=True):
                n_img += 1
                h, wd = r.orig_shape
                image_id = Path(r.path).stem
                b = r.boxes
                for k in range(len(b)):
                    x1, y1, x2, y2 = (float(v) for v in b.xyxy[k].tolist())
                    c = float(b.conf[k]); cl = int(b.cls[k])
                    if c < a.conf:  # 방어: predict 가 conf 필터를 적용하지만 재확인
                        continue
                    w.writerow([image_id, r.path, wd, h, k, repr(x1), repr(y1), repr(x2), repr(y2), cl, repr(c)])
                    n_det += 1; cls_cnt[cl] = cls_cnt.get(cl, 0) + 1
            if n_img % (a.batch * 20) == 0:
                print(f"[{n_img}/{len(imgs)}] dets={n_det}", flush=True)

    log = {
        "step": "6.2.1 detection 생성", "date": dt.datetime.now().isoformat(timespec="seconds"),
        "detector": a.detector, "detector_seed": a.seed, "training_condition": "HN3600",
        "split": a.split, "checkpoint": ckpt, "checkpoint_md5": md5(ckpt),
        "img_dir": str(img_dir), "n_images_listed": len(imgs), "n_images_processed": n_img,
        "n_detections_conf_ge": n_det, "n_detections_by_pred_cls": cls_cnt,
        "settings": {"conf": a.conf, "nms_iou": a.iou, "imgsz": a.imgsz, "max_det": a.max_det,
                     "device": a.device, "agnostic_nms": False, "half": False},
        "versions": {"ultralytics": ultralytics.__version__, "torch": torch.__version__,
                     "python": sys.version.split()[0], "git": git_commit(repo)},
        "elapsed_sec": round(time.time() - t0, 1), "output_csv": str(out_csv),
        "note": "confidence·bbox 는 반올림하지 않은 원값(repr). 1 checkpoint 1회 적용.",
    }
    out_log.write_text(json.dumps(log, ensure_ascii=False, indent=2))
    assert n_img == len(imgs), f"처리 이미지 수 불일치 {n_img} != {len(imgs)}"
    print(json.dumps({k: log[k] for k in ["n_images_processed", "n_detections_conf_ge", "n_detections_by_pred_cls", "elapsed_sec"]}))
    print("OK", out_csv, out_log)


if __name__ == "__main__":
    main()
