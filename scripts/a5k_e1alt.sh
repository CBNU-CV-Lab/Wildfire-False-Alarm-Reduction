#!/usr/bin/env bash
# ===== Fire R1 E1(문서 93 §1, 결과 열람 전) — 장면 비율 대체 구성 학습·평가 =====
# 1안(우선) n3eq3600 = 900×4, 2안 n3bal3600 = 1,051/446/1,051/1,052. 두 탐지기 × seed 3~7. 1안 10 run을 먼저 큐에 넣고 2안 10 run을 뒤에 둔다.
# 학습·3-track eval = chain_a5k.sh job()과 같은 명령(train.py b64d18ff, eval_harness.py d5887b68, HP 불변), 끝나면 conf 0.10 캐시 4종(eval_probes_c10.sh 규약).
# 1안 목록(data/dfire_n3eq3600_g2.yaml)이 아직 없으면 1안 job은 생길 때까지 기다린다(2안이 먼저 시작되지 않게 — 사용자 "1안 우선").
# 사용: nohup scripts/nrun.sh "R1 E1 alt" scripts/a5k_e1alt.sh > logs_hn/a5k_e1alt.log 2>&1 < /dev/null &
set -uo pipefail
PY=${PY:-python}
GPUS=${GPUS:-"0 1 2 3 4"}; MAXPER=1
notify(){ :; }; t(){ date '+%F %T'; }
W=ultralytics/cfg/models/v8/yolov8-waam.yaml; V=yolov8n.yaml
ev(){ r=$1; g=$2; es=$3; shift 3; d=runs/detect/runs/$r; [ -f $d/eval/$es/summary.json ] && return 0
  env EVAL_NAMES='smoke,fire' "$@" $PY eval_harness.py --run-id $r --weights $d/weights/best.pt --eval-set $es --conf 0.10 --iou 0.5 --imgsz 640 --device $g "${EXTRA[@]}" >> logs_hn/evalc10_$r.log 2>&1 || echo "FAIL $r $es"; }
c10(){ r=$1; g=$2
  EXTRA=(--dataset dfire --data data/dfire_g2_valdir_eval.yaml);   ev $r $g dfire_val_c10
  EXTRA=(--dataset dfire --data data/dfire_g2_eval.yaml);          ev $r $g dfire_test_c10
  EXTRA=(--dataset fasdd --data data/fasdd.yaml);                  ev $r $g fasdd_clean_val_remap_c10 EVAL_GT_CLASS_MAP='0:1,1:0'
  EXTRA=(--dataset places365 --places-dir data/places365/val_256); ev $r $g places365_c10; }
job(){ # DATA MODEL SEED BASE GPU (chain_a5k.sh job() + c10)
  local DATA=$1 MODEL=$2 SEED=$3 RUN=${4}_a5k G=$5 D=runs/detect/runs/${4}_a5k W8=runs/detect/runs/${4}_a5k/weights/best.pt T0=$(date +%s)
  if [ ! -f $D/TRAIN_DONE ]; then [ -d $D ] && { echo "=== RESET $RUN (미완 잔재 제거)"; rm -rf $D; }; echo "=== TRAIN $RUN GPU$G $(t)"
    $PY train.py --data $DATA --name $RUN --seed $SEED --model $MODEL --device $G > logs_hn/train_$RUN.log 2>&1 && [ -f $W8 ] && touch $D/TRAIN_DONE
    [ -f $D/TRAIN_DONE ] || { echo "FAIL train $RUN"; notify "R1 E1 FAIL train $RUN"; return 1; }; fi
  if [ ! -f $D/eval/places365/summary.json ]; then echo "=== EVAL $RUN GPU$G $(t)"
    { EVAL_NAMES='smoke,fire' $PY eval_harness.py --run-id $RUN --weights $W8 --eval-set dfire_test --dataset dfire --data data/dfire_g2_eval.yaml --conf 0.25 --iou 0.5 --imgsz 640 --device $G
      EVAL_NAMES='smoke,fire' EVAL_GT_CLASS_MAP='0:1,1:0' $PY eval_harness.py --run-id $RUN --weights $W8 --eval-set fasdd_clean_val_remap --dataset fasdd --data data/fasdd.yaml --conf 0.25 --iou 0.5 --imgsz 640 --device $G
      EVAL_NAMES='smoke,fire' $PY eval_harness.py --run-id $RUN --weights $W8 --eval-set places365 --dataset places365 --places-dir data/places365/val_256 --conf 0.25 --iou 0.5 --imgsz 640 --device $G
    } > logs_hn/eval_$RUN.log 2>&1 || echo "WARN eval $RUN"; fi
  c10 $RUN $G; local EL=$(( $(date +%s) - T0 )); echo "=== DONE $RUN $(t) ($((EL/60)) min)"
  notify "R1 E1 done $RUN $((EL/60))min"; }
CF=(); for tag in n3eq3600 n3bal3600; do for s in 3 4 5 6 7; do for m in "$W waam" "$V v8n"; do set -- $m; CF+=("data/dfire_${tag}_g2.yaml $1 $s ${2}_dfireF1${tag}_s${s}"); done; done; done
notify "R1 E1 alt start $(t) jobs=${#CF[@]}"; echo "start $(t) jobs=${#CF[@]}"
pids=()
for cfg in "${CF[@]}"; do set -- $cfg
  [ -f runs/detect/runs/${4}_a5k/eval/places365_c10/summary.json ] && { echo "=== SKIP ${4}_a5k"; continue; }
  until [ -f $1 ]; do sleep 60; done
  while :; do free=""; for g in $GPUS; do c=$(pgrep -fc -- "train.py .*--device $g\$"); [ "$c" -lt "$MAXPER" ] && { free=$g; break; }; done; [ -n "$free" ] && break; sleep 60; done
  job $1 $2 $3 $4 $free & pids+=($!); sleep 90
done; wait "${pids[@]}"
nf=$(grep -c '^FAIL' logs_hn/a5k_e1alt.log); echo "done $(t) FAIL $nf"; notify "R1 E1 alt 완료 $(t) FAIL $nf"
