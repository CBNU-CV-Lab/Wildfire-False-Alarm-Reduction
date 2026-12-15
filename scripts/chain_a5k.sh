#!/usr/bin/env bash
# A5000 detector 체인 (chain_hn7.sh 학습·평가 명령 동일, run ID 접미사 _a5k, GPU 병렬, run마다 메일).
#   Tier 1: 학습 동등성 4 run (baseline·HN3600 × 2 det, seed 0) → compare_a5k.py 판정(통과 여부와 무관하게 계속)
#   Tier 2: HN scaling seed 3 = 2 det × 6조건 = 12 run
# 사용: nohup scripts/nrun.sh "a5k chain" scripts/chain_a5k.sh > logs_hn/chain_a5k.log 2>&1 &     환경: GPUS="0 1 2 3 4" TIERS="1 2"
set -uo pipefail
PY=${PY:-python}
GPUS=${GPUS:-"0 1 2 3 4"}; TIERS=${TIERS:-"1 2"}; MAXPER=${MAXPER:-1}   # GPU 당 동시 detector run 상한 (다른 체인 포함해 pgrep 으로 셈)
notify(){ :; }; t(){ date '+%F %T'; }
WAAM=ultralytics/cfg/models/v8/yolov8-waam.yaml; V8N=yolov8n.yaml; PLACES=data/places365/val_256; mkdir -p logs_hn
T1=( "data/dfire_g2.yaml         $WAAM 0 waam_dfireF1_s0"      "data/dfire_n3c3600_g2.yaml $WAAM 0 waam_dfireF1n3c3600_s0"
     "data/dfire_g2.yaml         $V8N  0 v8n_dfireF1_s0"       "data/dfire_n3c3600_g2.yaml $V8N  0 v8n_dfireF1n3c3600_s0" )
T2=(); for m in "$WAAM waam" "$V8N v8n"; do set -- $m; for c in "" n3c250 n3c500 n3c1000 n3c2000 n3c3600; do
  [ -z "$c" ] && T2+=("data/dfire_g2.yaml $1 3 ${2}_dfireF1_s3") || T2+=("data/dfire_${c}_g2.yaml $1 3 ${2}_dfireF1${c}_s3"); done; done

job(){ # DATA MODEL SEED BASE GPU  → 학습 + 3-track eval (chain_hn7 원문 인자, device 만 GPU)
  local DATA=$1 MODEL=$2 SEED=$3 RUN=${4}_a5k G=$5 D=runs/detect/runs/${4}_a5k W=runs/detect/runs/${4}_a5k/weights/best.pt T0=$(date +%s)
  if [ ! -f $D/TRAIN_DONE ]; then [ -d $D ] && { echo "=== RESET $RUN (미완 잔재 제거)"; rm -rf $D; }; echo "=== TRAIN $RUN GPU$G $(t)"
    $PY train.py --data $DATA --name $RUN --seed $SEED --model $MODEL --device $G > logs_hn/train_$RUN.log 2>&1 && [ -f $W ] && touch $D/TRAIN_DONE
    [ -f $D/TRAIN_DONE ] || { echo "FAIL train $RUN"; notify "a5k FAIL train $RUN (logs_hn/train_$RUN.log)"; return 1; }; fi
  if [ ! -f runs/detect/runs/$RUN/eval/places365/summary.json ]; then echo "=== EVAL $RUN GPU$G $(t)"
    { EVAL_NAMES='smoke,fire' $PY eval_harness.py --run-id $RUN --weights $W --eval-set dfire_test --dataset dfire --data data/dfire_g2_eval.yaml --conf 0.25 --iou 0.5 --imgsz 640 --device $G
      EVAL_NAMES='smoke,fire' EVAL_GT_CLASS_MAP='0:1,1:0' $PY eval_harness.py --run-id $RUN --weights $W --eval-set fasdd_clean_val_remap --dataset fasdd --data data/fasdd.yaml --conf 0.25 --iou 0.5 --imgsz 640 --device $G
      EVAL_NAMES='smoke,fire' $PY eval_harness.py --run-id $RUN --weights $W --eval-set places365 --dataset places365 --places-dir $PLACES --conf 0.25 --iou 0.5 --imgsz 640 --device $G
    } > logs_hn/eval_$RUN.log 2>&1 || echo "WARN eval $RUN"; fi
  local EL=$(( $(date +%s) - T0 )); echo "=== DONE $RUN $(t) ($((EL/60)) min)"
  notify "a5k done $RUN $((EL/60))min best $(md5sum $W | cut -c1-8) | $(python -c "import json;d=json.load(open('runs/detect/runs/$RUN/eval/places365/summary.json'));print('P365 FP',d['fp'])" 2>/dev/null)"
}
run_tier(){ # 이름 배열 → GPU 슬롯 병렬
  local -n CF=$1; local pids=()
  for cfg in "${CF[@]}"; do set -- $cfg
    if [ -f runs/detect/runs/${4}_a5k/eval/places365/summary.json ]; then echo "=== SKIP ${4}_a5k (done)"; continue; fi
    while :; do free=""; for g in $GPUS; do c=$(pgrep -fc -- "train.py .*--device $g\$"); [ "$c" -lt "$MAXPER" ] && { free=$g; break; }; done; [ -n "$free" ] && break; sleep 60; done
    job $1 $2 $3 $4 $free & pids+=($!); sleep 90
  done; [ ${#pids[@]} -gt 0 ] && wait "${pids[@]}"; return 0
}
notify "a5k chain start $(t) tiers=$TIERS gpus=$GPUS"
for tier in $TIERS; do
  case $tier in
    1) echo "##### Tier 1 학습 동등성 4 run $(t)"; run_tier T1; $PY scripts/compare_a5k.py --runs waam_dfireF1_s0 waam_dfireF1n3c3600_s0 v8n_dfireF1_s0 v8n_dfireF1n3c3600_s0 | tee -a logs_hn/a5k_equiv.txt
       notify "a5k Tier1 동등성: $(grep -o '[0-9]*/[0-9]* 통과' logs_hn/a5k_equiv.txt | tail -1) — logs_hn/a5k_equiv.txt" ;;
    2) echo "##### Tier 2 HN seed 3 12 run $(t)"; run_tier T2; $PY scripts/compare_a5k.py | tail -3; notify "a5k Tier2 seed3 12 run 완료 $(t)" ;;
  esac
done
echo "##### a5k chain DONE $(t)"; notify "a5k chain DONE $(t)"
