#!/usr/bin/env bash
# Cross-dataset test: the WLASL-100 pose models, tested on ASL Citizen clips of the same words
# (different people, their own webcams and rooms, none seen in training).
#
#   caffeinate -i bash scripts/run_aslcitizen_test.sh 2>&1 | tee aslcitizen_log.txt
#
# Needs data/asl_citizen/splits/*.csv and data/asl_citizen/videos/ (from ASL_Citizen.zip),
# splits/wlasl100.csv and the runs from scripts/run_phase3_pose.sh. Safe to re-run.

cd "$(dirname "$0")/.." || exit 1

CSV=splits/aslcitizen_wlasl100.csv
KP=data/kp_aslcitizen

if [ ! -d data/asl_citizen/videos ]; then echo "!! data/asl_citizen/videos not found. Move the ASL_Citizen folder to data/asl_citizen first."; exit 1; fi

echo "== $(date '+%a %H:%M') matching ASL Citizen words to WLASL-100"
python scripts/make_aslcitizen_csv.py --vocab splits/wlasl100.csv --splits test --out "$CSV" || exit 1

echo "== $(date '+%a %H:%M') extracting keypoints (skips clips already done)"
python extract_keypoints.py --split-csv "$CSV" --videos-root data/asl_citizen/videos --out-root "$KP" || exit 1

for run in runs/keypoint_*wlasl100_seed*; do
  [ -f "$run/best.pt" ] || continue
  echo "== testing $(basename "$run") on ASL Citizen"
  python evaluate.py --run "$run" --split-csv "$CSV" --data-root "$KP" --tag external --device cpu > /dev/null \
    && python -c "import json;m=json.load(open('$run/external_metrics.json'));print(f\"   accuracy {m['accuracy']:.3f}  top5 {m.get('top5_accuracy',0):.3f}  macro-F1 {m['macro_f1']:.3f}\")" \
    || echo "!! FAILED: $run"
done

python compare_results.py --runs runs --out results
echo "== $(date '+%a %H:%M') done. See the 'external' columns in results/results.md"
