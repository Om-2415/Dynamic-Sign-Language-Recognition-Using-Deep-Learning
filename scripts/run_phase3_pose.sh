#!/usr/bin/env bash
# Phase 3, Experiment 5 with pose keypoints on WLASL-100:
# MediaPipe keypoints -> bidirectional GRU / LSTM / no temporal model, 3 seeds each.
#
#   caffeinate -i bash scripts/run_phase3_pose.sh 2>&1 | tee phase3_pose_log.txt
#
# Needs splits/wlasl100.csv (prepare_video.py) and mediapipe installed.
# Safe to re-run: finished extraction and runs are skipped. About 1-1.5 hours in total.

cd "$(dirname "$0")/.." || exit 1

SPLIT=splits/wlasl100.csv
KP=data/kp_wlasl100
# small model, trained on the CPU (fast for tiny recurrent nets and avoids GPU kernel gaps)
COMMON="--task keypoint --seq-len 32 --hidden 192 --layers 2 --bidirectional --hflip --dropout 0.4 \
--epochs 150 --patience 30 --batch-size 32 --lr 1e-3 --weight-decay 0.01 --workers 0 --device cpu"

if [ ! -f "$SPLIT" ]; then echo "!! $SPLIT not found. Run prepare_video.py for WLASL-100 first."; exit 1; fi

echo "== $(date '+%a %H:%M') extracting keypoints (skips clips already done)"
python extract_keypoints.py --split-csv "$SPLIT" --videos-root data/wlasl/videos --out-root "$KP" || exit 1

for seed in 0 1 2; do
  for rnn in gru lstm none; do
    name="keypoint_pose+${rnn}_bi_mirror_wlasl100_seed${seed}"
    if [ -f "runs/$name/test_metrics.json" ]; then echo "== skip $name (already done)"; continue; fi
    echo "== $(date '+%a %H:%M') training $name"
    if python train.py $COMMON --rnn "$rnn" --seed "$seed" --data-root "$KP" --split-csv "$SPLIT"; then
      python evaluate.py --run "runs/$name" --device cpu || echo "!! evaluation FAILED: $name"
    else
      echo "!! training FAILED: $name (continuing)"
    fi
  done
done

python compare_results.py --runs runs --out results
echo "== $(date '+%a %H:%M') pose batch finished. Results in results/results.md"
