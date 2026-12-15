import sys, os, csv; sys.path.insert(0,'.')
from ultralytics import YOLO
run=sys.argv[1]; w=f'runs/detect/runs/{run}/weights/best.pt'
SETS=[('dfire_test','data/dfire_g2_eval.yaml'),('fasdd_remap','data/fasdd_remap.yaml')]
SETS=[s for s in SETS if s[0] in os.environ.get('MAP_TRACKS','dfire_test,fasdd_remap').split(',')]
out='runs/detect/map_summary_g2.csv'
rows=list(csv.DictReader(open(out))) if os.path.exists(out) else []
done={(r['run'],r['track']) for r in rows}
for tag,yml in SETS:
    if (run,tag) in done: print('skip',run,tag); continue
    r=YOLO(w).val(data=yml, imgsz=640, batch=16, device=0, plots=False, verbose=False,
                  project='runs/detect/mapval', name=f'{run}_{tag}', exist_ok=True)
    rows.append(dict(run=run, track=tag, mAP50=f'{r.box.map50:.5f}', mAP50_95=f'{r.box.map:.5f}',
                     AP50_idx0_smoke=f'{r.box.ap50[0]:.5f}', AP50_idx1_fire=f'{r.box.ap50[1]:.5f}'))
    print(f'{run:28s} {tag:12s} mAP50={r.box.map50:.5f} mAP50-95={r.box.map:.5f}', flush=True)
    with open(out,'w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
