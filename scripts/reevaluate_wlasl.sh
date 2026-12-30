#!/usr/bin/env bash
# Recompute test metrics for every WLASL-100 run with the corrected macro-F1
# (averaged over the classes present in the test set). No retraining. A few minutes.
#
#   bash scripts/reevaluate_wlasl.sh 2>&1 | tee reevaluate_log.txt

cd "$(dirname "$0")/.." || exit 1
for d in runs/*_wlasl100_seed*; do
  [ -f "$d/best.pt" ] || continue
  echo "== $d"
  python evaluate.py --run "$d" | grep -E '"accuracy"|"macro_f1"|"n_classes_in_test"' || echo "!! FAILED: $d"
done
python compare_results.py --runs runs --out results
