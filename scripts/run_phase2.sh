#!/usr/bin/env bash
# Phase 2 batch: remaining static runs, repeated seeds, external tests, MPS latency, results table.
#
#   caffeinate -i bash scripts/run_phase2.sh 2>&1 | tee phase2_log.txt
#
# Runs in order of importance, so stopping early still leaves useful results.
# Safe to re-run: any run whose external test already exists is skipped.
# Total time on an M-series MacBook: roughly 8-10 hours (good for overnight).

cd "$(dirname "$0")/.." || exit 1

DATA=data/asl_alphabet/asl_alphabet_train/asl_alphabet_train
SPLIT=splits/static_random.csv
EXT_CSV=splits/external_test.csv
EXT_ROOT=data/asl_test_external
PRETRAINED="--epochs 8 --patience 3 --freeze-epochs 1"   # same settings as the seed-0 runs
SCRATCH="--epochs 30"                                     # same settings as the custom CNN seed-0 run

run_name() {  # arch aug seed
  local suffix=""
  [ "$2" != "standard" ] && suffix="_aug-$2"
  echo "static_${1}${suffix}_static_random_seed${3}"
}

run() {  # arch aug seed [extra train args...]
  local arch=$1 aug=$2 seed=$3
  shift 3
  local name
  name=$(run_name "$arch" "$aug" "$seed")
  if [ -f "runs/$name/external_metrics.json" ]; then
    echo "== skip $name (already done)"
    return
  fi
  echo "== $(date '+%a %H:%M') training $name"
  if ! python train.py --task static --arch "$arch" --aug "$aug" --seed "$seed" \
        --data-root "$DATA" --split-csv "$SPLIT" "$@"; then
    echo "!! training FAILED: $name (continuing with the next run)"
    return
  fi
  python evaluate.py --run "runs/$name" --split-csv "$EXT_CSV" --data-root "$EXT_ROOT" --tag external \
    || echo "!! external evaluation FAILED: $name"
}

# 1. EfficientNet-B0 with robust augmentation (+ robustness test)
run efficientnet_b0 robust 0 $PRETRAINED
R=runs/$(run_name efficientnet_b0 robust 0)
[ -d "$R" ] && [ ! -f "$R/robustness.csv" ] && python robustness.py --run "$R"

# 2-5. Repeated seeds for mean +/- std
for s in 1 2; do run mobilenet_v3_large robust   "$s" $PRETRAINED; done
for s in 1 2; do run mobilenet_v3_large standard "$s" $PRETRAINED; done
for s in 1 2; do run efficientnet_b0    robust   "$s" $PRETRAINED; done
for s in 1 2; do run efficientnet_b0    standard "$s" $PRETRAINED; done

# 6. Custom CNN seeds (slowest, least important - last)
for s in 1 2; do run custom_cnn standard "$s" $SCRATCH; done

# 7. Latency on the Mac GPU (MPS) for the seed-0 models
for name in $(run_name custom_cnn standard 0) $(run_name mobilenet_v3_large standard 0) \
            $(run_name mobilenet_v3_large robust 0) $(run_name efficientnet_b0 standard 0) \
            $(run_name efficientnet_b0 robust 0); do
  if [ -d "runs/$name" ] && [ ! -f "runs/$name/efficiency_mps.json" ]; then
    echo "== MPS latency: $name"
    python evaluate.py --run "runs/$name" --split-csv "$EXT_CSV" --data-root "$EXT_ROOT" --tag external \
      --latency-device mps || echo "!! MPS latency FAILED: $name"
  fi
done

# 8. One table with everything
python compare_results.py --runs runs --out results
echo "== $(date '+%a %H:%M') Phase 2 batch finished. Results in results/results.md"
