#!/usr/bin/env bash
# Phase 4: does more training data change the pooling vs GRU vs LSTM result?
#
#   caffeinate -i bash scripts/run_phase4_aslcitizen.sh 2>&1 | tee phase4_log.txt
#
# A) train on ASL Citizen's training split (98 words), test on its unseen-signer test split
# B) train on WLASL-100 + ASL Citizen together, test on the same ASL Citizen test split
#    (and also on WLASL-100's own test split)
# Both use the same 1,705 test clips as the Phase 3 cross-dataset test (WLASL-only training),
# so the three numbers compare directly. Safe to re-run: finished steps are skipped.

cd "$(dirname "$0")/.." || exit 1

ASLC=splits/aslcitizen98.csv
COMB=splits/combined98.csv
KP_A=data/kp_aslcitizen
KP_C=data/kp_combined
COMMON="--task keypoint --seq-len 32 --hidden 192 --layers 2 --bidirectional --hflip --dropout 0.4 \
--epochs 150 --patience 30 --batch-size 32 --lr 1e-3 --weight-decay 0.01 --workers 0 --device cpu"

for f in splits/wlasl100.csv data/asl_citizen/splits/train.csv; do
  [ -f "$f" ] || { echo "!! $f not found"; exit 1; }
done

echo "== $(date '+%a %H:%M') ASL Citizen split: train / val / test for the WLASL-100 words"
python scripts/make_aslcitizen_csv.py --vocab splits/wlasl100.csv --splits train val test --out "$ASLC" || exit 1

echo "== $(date '+%a %H:%M') extracting keypoints (test clips are already done and skipped)"
python extract_keypoints.py --split-csv "$ASLC" --videos-root data/asl_citizen/videos --out-root "$KP_A" || exit 1

echo "== $(date '+%a %H:%M') combined WLASL-100 + ASL Citizen split"
python scripts/make_combined_csv.py --part wlasl=splits/wlasl100.csv=data/kp_wlasl100 \
  --part aslc="$ASLC"="$KP_A" --test-from aslc --out "$COMB" --kp-root "$KP_C" || exit 1

train_set() {  # split_csv keypoint_root extra_eval
  local csv=$1 kp=$2 extra=$3 stem
  stem=$(basename "$csv" .csv)
  for seed in 0 1 2; do
    for rnn in gru lstm none; do
      name="keypoint_pose+${rnn}_bi_mirror_${stem}_seed${seed}"
      if [ -f "runs/$name/test_metrics.json" ]; then echo "== skip $name (already done)"; continue; fi
      echo "== $(date '+%a %H:%M') training $name"
      if python train.py $COMMON --rnn "$rnn" --seed "$seed" --data-root "$kp" --split-csv "$csv"; then
        python evaluate.py --run "runs/$name" --device cpu > /dev/null || echo "!! evaluation FAILED: $name"
        if [ -n "$extra" ]; then
          python evaluate.py --run "runs/$name" --split test_wlasl --tag wlasltest --device cpu > /dev/null \
            || echo "!! WLASL-test evaluation FAILED: $name"
        fi
        python -c "import json;m=json.load(open('runs/$name/test_metrics.json'));print(f\"   ASL Citizen test: acc {m['accuracy']:.3f}  top5 {m.get('top5_accuracy',0):.3f}  macro-F1 {m['macro_f1']:.3f}\")"
        [ -n "$extra" ] && [ -f "runs/$name/wlasltest_metrics.json" ] && python -c "import json;m=json.load(open('runs/$name/wlasltest_metrics.json'));print(f\"   WLASL-100 test:   acc {m['accuracy']:.3f}  top5 {m.get('top5_accuracy',0):.3f}  macro-F1 {m['macro_f1']:.3f}\")"
      else
        echo "!! training FAILED: $name (continuing)"
      fi
    done
  done
}

train_set "$ASLC" "$KP_A" ""
train_set "$COMB" "$KP_C" "wlasl"

python compare_results.py --runs runs --out results
echo "== $(date '+%a %H:%M') Phase 4 finished. Results in results/results.md"
