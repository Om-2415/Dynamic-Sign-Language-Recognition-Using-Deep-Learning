#!/usr/bin/env bash
# Phase 3, Experiment 5 on WLASL-100: CNN + LSTM, CNN + GRU and the no-temporal ablation.
#
#   caffeinate -i bash scripts/run_phase3_wlasl.sh 2>&1 | tee phase3_wlasl_log.txt
#
# Needs splits/wlasl100.csv and data/frames_wlasl100 from prepare_video.py (see the README).
# Safe to re-run: finished runs are skipped. Roughly 2.5-3.5 hours on an M-series MacBook.

cd "$(dirname "$0")/.." || exit 1

FRAMES=data/frames_wlasl100
SPLIT=splits/wlasl100.csv
ARCH=mobilenet_v3_large
COMMON="--task dynamic --arch $ARCH --seq-len 16 --batch-size 8 --epochs 30 --patience 7 --freeze-epochs 2"

if [ ! -f "$SPLIT" ]; then
  echo "!! $SPLIT not found. Run prepare_video.py for WLASL-100 first."
  exit 1
fi

for rnn in lstm gru none; do
  name="dynamic_${ARCH}+${rnn}_wlasl100_seed0"
  if [ -f "runs/$name/test_metrics.json" ]; then
    echo "== skip $name (already done)"
    continue
  fi
  echo "== $(date '+%a %H:%M') training $name"
  if python train.py $COMMON --rnn "$rnn" --data-root "$FRAMES" --split-csv "$SPLIT"; then
    python evaluate.py --run "runs/$name" || echo "!! evaluation FAILED: $name"
  else
    echo "!! training FAILED: $name (continuing)"
  fi
done

python compare_results.py --runs runs --out results
echo "== $(date '+%a %H:%M') WLASL-100 batch finished. Results in results/results.md"
