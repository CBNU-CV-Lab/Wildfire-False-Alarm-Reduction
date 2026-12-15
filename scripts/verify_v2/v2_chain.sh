#!/usr/bin/env bash
# verifier v2 체인 (문서 43 §C, 비정본·탐색). 대상 = A5000 {waam,v8n} × {Baseline, HN3600} × seed 3·4·5 = 12 detector.
#   STAGES="infer build train score" 중 원하는 단계만 실행(기본 전부). 각 단계는 완료분 skip.
#   infer : eval_harness conf 0.10 → <run>/eval/{dfire_train_c10, gpool_g10000_c10}   (dfire_val_c10 은 프로브 캐시 체인이 만든다)
#   build : scripts/verify_v2/v2.py build   → runs/verify_v2/<run>/crop_manifest.csv
#   train : v2.py train --variant ext / in  → V_ext.pt, V_in.pt
#   score : v2.py score                     → scores_<variant>_<eval-set>.parquet (프로브 캐시가 있는 eval-set 만; 나중에 다시 돌리면 채워진다)
#   MODE=gpu(lane = GPU 0..4) | cpu(LANES 개 × 8 스레드, nice 19)
# 사용: STAGES="infer build" MODE=cpu LANES=2 nohup scripts/verify_v2/v2_chain.sh > logs_hn/v2_chain_$(date +%m%d%H%M).log 2>&1 < /dev/null &
MODE=${MODE:-gpu}; STAGES=${STAGES:-"infer build train score"}; mkdir -p runs/verify_v2/logs
if [ $MODE = cpu ]; then LANES=${LANES:-2}; export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8; NICE="nice -n 19"; else LANES=5; NICE=""; fi
RUNS=""; for d in waam v8n; do for t in "" n3c3600; do for s in 3 4 5; do RUNS="$RUNS ${d}_dfireF1${t}_s${s}_a5k"; done; done; done
has(){ [[ " $STAGES " == *" $1 "* ]]; }
one(){ r=$1; k=$2; [ $MODE = cpu ] && { dev=cpu; tdev=cpu; } || { dev=$k; tdev=cuda:$k; }; d=runs/detect/runs/$r; L=runs/verify_v2/logs/$r.log
  if has infer; then
    [ -f $d/eval/dfire_train_c10/summary.json ] || EVAL_NAMES='smoke,fire' $NICE python eval_harness.py --run-id $r --weights $d/weights/best.pt --eval-set dfire_train_c10 --dataset dfire --data data/dfire_g2_traindir_eval.yaml --conf 0.10 --iou 0.5 --imgsz 640 --device $dev >> $L 2>&1 || echo "FAIL $r infer train"
    [ -f $d/eval/gpool_g10000_c10/summary.json ] || EVAL_NAMES='smoke,fire' $NICE python eval_harness.py --run-id $r --weights $d/weights/best.pt --eval-set gpool_g10000_c10 --dataset places365 --places-dir data/gpool_g10000 --conf 0.10 --iou 0.5 --imgsz 640 --device $dev >> $L 2>&1 || echo "FAIL $r infer gpool"
  fi
  if has build; then [ -f $d/eval/dfire_val_c10/summary.json ] && $NICE python scripts/verify_v2/v2.py build --run $r --workers 8 >> $L 2>&1 || echo "FAIL $r build"; fi
  for v in ext in; do
    if has train; then $NICE python scripts/verify_v2/v2.py train --run $r --variant $v --device $tdev >> $L 2>&1 || echo "FAIL $r train $v"; fi
    if has score; then [ -f runs/verify_v2/$r/V_$v.pt ] && $NICE python scripts/verify_v2/v2.py score --run $r --variant $v --device $tdev >> $L 2>&1 || echo "FAIL $r score $v"; fi
  done; echo "run done $r $(date '+%F %T')"; }
lane(){ k=$1; shift; for r in "$@"; do one $r $k; done; echo "lane $k done $(date)"; }
i=0; for k in $(seq 0 $((LANES-1))); do declare -a "L$k=()"; done
for r in $RUNS; do eval "L$((i%LANES))+=(\$r)"; i=$((i+1)); done
echo "start $(date) runs=$i lanes=$LANES mode=$MODE stages=$STAGES"
for k in $(seq 0 $((LANES-1))); do eval "lane $k \"\${L$k[@]}\" &"; done
wait; echo "done $(date)"; ls runs/verify_v2/*/crop_manifest.csv 2>/dev/null | wc -l; ls runs/verify_v2/*/V_*.pt 2>/dev/null | wc -l
