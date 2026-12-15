# A5000 mAP50 (best.pt + yolo val, map_g2.py 와 같은 설정) — run 별 csv 를 runs/detect/mapval_a5k/<run>_<track>.csv 에 쓴다 (lane 병렬 안전). 2026-10-29
import sys, os, csv; sys.path.insert(0, ".")
from ultralytics import YOLO
run = sys.argv[1]; dev = int(os.environ.get("MAP_DEV", "0")); w = f"runs/detect/runs/{run}/weights/best.pt"
SETS = [("dfire_test", "data/dfire_g2_eval.yaml"), ("fasdd_remap", os.environ.get("MAP_FASDD_YAML", "data/fasdd_remap.yaml"))]
os.makedirs("runs/detect/mapval_a5k", exist_ok=True)
for tag, yml in SETS:
    out = f"runs/detect/mapval_a5k/{run}_{tag}.csv"
    if os.path.exists(out): print("skip", run, tag); continue
    r = YOLO(w).val(data=yml, imgsz=640, batch=16, device=dev, plots=False, verbose=False, project="runs/detect/mapval_a5k/tmp", name=f"{run}_{tag}", exist_ok=True)
    row = dict(run=run, track=tag, mAP50=f"{r.box.map50:.5f}", mAP50_95=f"{r.box.map:.5f}", AP50_idx0_smoke=f"{r.box.ap50[0]:.5f}", AP50_idx1_fire=f"{r.box.ap50[1]:.5f}", weights=w)
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(row.keys())); wr.writeheader(); wr.writerow(row)
    print(f"{run:34s} {tag:12s} mAP50={r.box.map50:.5f} mAP50-95={r.box.map:.5f}", flush=True)
