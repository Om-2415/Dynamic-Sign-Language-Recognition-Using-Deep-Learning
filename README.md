# Dynamic Sign Language Recognition Using Deep Learning

Recognising American Sign Language (ASL) from a camera at two levels: **static fingerspelled letters**
from single images (27 classes) and **dynamic word signs** from short videos (100 WLASL words). The focus
is honest evaluation: leakage checks, independent test sets, unseen signers, three seeds per model,
robustness tests and real-time latency.

Team: Om Saxena (S24CSEU2608), Arnav Vats (S24CSEU2580). Course: Intelligent Model Design Using AI.

| # | Experiment | Script | Main outputs (in `runs/<run>/`) |
|---|---|---|---|
| 1 | Custom CNN baseline | `train.py --task static --arch custom_cnn` | `test_metrics.json`, confusion matrix |
| 2 | Transfer learning | `train.py --task static --arch mobilenet_v3_large / efficientnet_b0 [--aug robust]` | + `efficiency.json` (params, MB, ms) |
| 3 | Robustness to image variation | `robustness.py` | `robustness.csv`, `robustness.png` |
| 4 | Unseen signers / cross-dataset | `scripts/run_aslcitizen_test.sh`, `scripts/run_phase4_aslcitizen.sh` | `external_metrics.json` |
| 5 | Dynamic signs: RGB CNN+LSTM/GRU and pose keypoints + GRU/LSTM/none | `train.py --task dynamic / keypoint` | same as 1 |
| 6 | Temporal smoothing | `stability.py`; EMA in the demo | `stability.csv` |
| 7 | Real-time prototype | `demo/app.py` (browser), `webcam.py` (OpenCV) | live letters and live words |
| – | All results in one table | `compare_results.py` | `results/results.md`, `summary.csv` |

## Project status

| Phase | Scope | Status |
|---|---|---|
| Phase 1 | Code base for all experiments, smoke test, leakage check, custom CNN, robustness | Complete |
| Phase 2 | Transfer learning (MobileNetV3-L, EfficientNet-B0), robust augmentation, 3 seeds, latency | Complete |
| Phase 3 | Word signs on WLASL-100: RGB CNN+RNN vs MediaPipe keypoints; unseen-signer test on ASL Citizen; demo app | Complete |
| Phase 4 | Training with ASL Citizen data (more data for GRU/LSTM); live webcam word recognition | Complete |

## Results

### Static letters (27 classes, mean ± std over 3 seeds)

92.4% of the random-split test images are near-duplicates of training images (dHash), so every model scores
≈100% there. The independent test set (810 photos from other people and places) is the real measure.

| Model | External accuracy | Macro-F1 | Params | CPU latency | Mac GPU (MPS) |
|---|---|---|---|---|---|
| **MobileNetV3-Large + robust aug** | **0.762 ± 0.004** | 0.739 | 3.00 M | 43 ms | 5.9 ms |
| EfficientNet-B0 | 0.744 ± 0.017 | 0.720 | 4.04 M | 89 ms | 7.1 ms |
| EfficientNet-B0 + robust aug | 0.731 ± 0.025 | 0.709 | 4.04 M | 90 ms | 7.1 ms |
| MobileNetV3-Large | 0.716 ± 0.007 | 0.690 | 3.00 M | 44 ms | 5.8 ms |
| Custom CNN (scratch) | 0.409 ± 0.032 | 0.409 | 1.18 M | 8.3 ms | 2.1 ms |

Robust augmentation = zoom 0.6–1.3 + Gaussian noise. It cut the noise-induced accuracy drop of MobileNetV3
from 57.1 to 0.5 points (EfficientNet-B0: 97.9 → 0.4).

### Word signs (WLASL-100, mean ± std over 3 seeds)

Only 1,013 of the 2,038 WLASL-100 videos are still online; the test split has 100 clips.

| Input | Temporal model | WLASL-100 top-1 | Top-5 | ASL Citizen top-1 (11 unseen signers, no retraining) | Params |
|---|---|---|---|---|---|
| RGB frames (MobileNetV3-L) | LSTM / GRU / none | 0.04 / 0.09 / 0.10 | 0.12–0.27 | – | 3–4 M |
| Pose keypoints | BiLSTM | 0.533 ± 0.040 | 0.817 | 0.311 ± 0.029 | 1.65 M |
| Pose keypoints | BiGRU | 0.607 ± 0.021 | 0.830 | 0.408 ± 0.033 | 1.28 M |
| **Pose keypoints** | **none (mean+max pooling)** | **0.643 ± 0.035** | 0.850 | **0.505 ± 0.012** (top-5 0.763) | 0.14 M |

Published WLASL-100 results for comparison: Pose-GRU 46.51%, Pose-TGCN 55.43%, I3D 65.89% (Li et al., WACV 2020),
SPOTER 63.18% (Bohacek & Hruz, WACVW 2022). Not directly comparable (half the videos, different test set).

### Phase 4: more training data (mean ± std over 3 seeds)

Same pose models, trained on more signers. All rows are tested on the **same 1,705 ASL Citizen clips from
11 signers never seen in training** (98 words, chance ≈ 1%).

| Training data | Pooling (none) | BiGRU | BiLSTM |
|---|---|---|---|
| WLASL-100 only (Phase 3) | 0.505 ± 0.012 | 0.408 ± 0.033 | 0.311 ± 0.029 |
| ASL Citizen train split | 0.887 ± 0.002 | 0.860 ± 0.012 | 0.838 ± 0.003 |
| **WLASL-100 + ASL Citizen** | **0.902 ± 0.000** | 0.878 ± 0.014 | 0.851 ± 0.003 |

The combined models on WLASL-100's own test split (100 clips): pooling **0.790 ± 0.017** (top-5 0.910),
BiGRU 0.770 ± 0.030 (top-5 0.923), BiLSTM 0.747 ± 0.021 (top-5 0.910), up from 0.643 / 0.607 / 0.533 with
WLASL-only training.

* Training on webcam videos from many signers lifted unseen-signer accuracy from 50.5% to 90.2%.
* More data narrowed the gap between pooling and the recurrent models (GRU: 9.7 → 2.4 points,
  LSTM: 19.4 → 5.1 points) but did not reverse it. Order-free pooling with velocity features stays the most
  accurate, the most stable across seeds and about 10× smaller.

Per-phase summaries: [`reports/phase2`](reports/phase2/), [`reports/phase3`](reports/phase3/),
[`reports/phase4`](reports/phase4/); the combined table is [`reports/results.md`](reports/results.md).

## Demo app

```bash
python demo/app.py
```

Runs on the laptop and opens http://localhost:8000:

* **How it works**: both pipelines and the headline findings.
* **Letters live**: fingerspell into the webcam; held signs are typed into a text strip.
* **Word signs**: WLASL-100 test clips with the MediaPipe skeleton drawn on top and the model's top-5 words.
* **Words live**: sign a word in front of the webcam. MediaPipe tracks your hands and body every frame;
  recording starts when your hands come up and stops when they go down (or press *Record 3 seconds*),
  then the word model shows its top-5 and types the word. Uses the best Phase 4 model when it exists.
* **Test a photo**, **Results**, **Record signs**.

Options: `--run` (letter model), `--pose-run` (word clips), `--live-run` (live words), each `auto` by default.

## Reproducing the word-sign experiments

```bash
pip install mediapipe
# WLASL-100 (Kaggle risangbaskoro/wlasl-processed in data/wlasl)
python prepare_video.py --wlasl-json data/wlasl/WLASL_v0.3.json --videos-root data/wlasl/videos --top-k 100 --frames-root data/frames_wlasl100 --mode predefined --num-frames 32 --out splits/wlasl100.csv
caffeinate -i bash scripts/run_phase3_wlasl.sh 2>&1 | tee phase3_wlasl_log.txt   # RGB baseline
caffeinate -i bash scripts/run_phase3_pose.sh 2>&1 | tee phase3_pose_log.txt     # keypoint models
# ASL Citizen (Microsoft download) in data/asl_citizen/{splits,videos}
caffeinate -i bash scripts/run_aslcitizen_test.sh 2>&1 | tee aslcitizen_log.txt  # cross-dataset test
caffeinate -i bash scripts/run_phase4_aslcitizen.sh 2>&1 | tee phase4_log.txt    # Phase 4 training
```

## 1. Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
# NVIDIA GPU: install the CUDA build of torch first, from the selector at https://pytorch.org
python smoke_test.py
```

`smoke_test.py` generates a small synthetic dataset and runs **every** script end to end
(about 2–5 minutes on a CPU, no downloads). If it ends with `SMOKE TEST PASSED`, your
environment is ready. The synthetic data is only there to test the code. Its numbers mean nothing.

## 2. Data

### Static (Experiments 1–4)

`prepare_static.py` accepts `root/<class>/<img>` or `root/<signer>/<class>/<img>` (or a
`--signer-regex` that reads the signer from file names).

* **Kaggle "ASL Alphabet"** works for Experiments 1–3, with two caveats the script surfaces
  for you. It essentially has one signer, so a signer-independent split is impossible.
  Its frames are near-duplicates, which inflates random-split accuracy. Run with
  `--check-duplicates` and report the near-duplicate rate. Consider `--exclude-classes J Z`
  (motion letters) and possibly `nothing space del`.
* For **Experiment 4** you need a dataset with signer ids, e.g. the Massey University ASL
  gesture dataset (5 signers) or your own photos from several classmates. Check the licence
  and availability of any dataset before using it.

```bash
python prepare_static.py --root data/asl_alphabet/asl_alphabet_train/asl_alphabet_train --mode random --exclude-classes J Z --check-duplicates --out splits/static_random.csv
python prepare_static.py --root data/multi_signer --layout signer/class --mode signer --out splits/static_signer.csv
```

Each call writes the split CSV and a `.report.json` with the signer overlap and warnings. Quote
these in the report's evaluation-protocol section.

**External test set.** Download Kaggle `danrasband/asl-alphabet-test` (30 images per class)
into `data/asl_test_external`, then:

```bash
python scripts/make_external_csv.py
python evaluate.py --run runs/static_custom_cnn_static_random_seed0 --split-csv splits/external_test.csv --data-root data/asl_test_external --tag external
```

The script maps folder names onto the training classes and removes duplicate files (the
Kaggle download contains every image twice).

**Datasets are not included in this repository.** Download them from their original sources
and follow their licences: [ASL Alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)
and [ASL Alphabet Test](https://www.kaggle.com/datasets/danrasband/asl-alphabet-test).

### Dynamic (Experiment 5)

`prepare_video.py` extracts a fixed number of uniformly spaced frames per clip (default 32)
and writes the split CSV. Recommended: **WLASL-100** (manageable size, official split) or
**AUTSL** (official split is signer-independent, which matches Experiment 4).

```bash
# WLASL-100 (videos from the official download/scraper; many source URLs are dead,
# so the script reports how many were found - put that number in the report)
python prepare_video.py --wlasl-json data/WLASL_v0.3.json --videos-root data/wlasl/videos --top-k 100 --frames-root data/frames_wlasl100 --mode predefined --out splits/wlasl100.csv

# AUTSL (verify the label-file format against your download; see from_autsl())
python prepare_video.py --autsl-labels train=data/autsl/train_labels.csv val=data/autsl/val_labels.csv test=data/autsl/test_labels.csv --autsl-classes data/autsl/SignList_ClassId_TR_EN.csv --videos-root data/autsl --frames-root data/frames_autsl --mode predefined --out splits/autsl.csv

# Your own recordings: videos/<signer>/<sign>/<clip>.mp4
python prepare_video.py --videos-root data/my_videos --layout signer/class --frames-root data/frames_mine --mode signer --out splits/mine_signer.csv
```

## 3. Running the experiments

Run each configuration with 3 seeds (`--seed 0/1/2`); `compare_results.py` reports mean ± std.

```bash
# Exp 1 - baseline from scratch
python train.py --task static --arch custom_cnn --data-root data/asl_alphabet/asl_alphabet_train/asl_alphabet_train --split-csv splits/static_random.csv --epochs 30

# Exp 2 - transfer learning (head only for 2 epochs, then fine-tune with backbone lr x0.1)
python train.py --task static --arch mobilenet_v3_large --data-root data/asl_alphabet/asl_alphabet_train/asl_alphabet_train --split-csv splits/static_random.csv --epochs 15 --freeze-epochs 2
python train.py --task static --arch efficientnet_b0 --data-root data/asl_alphabet/asl_alphabet_train/asl_alphabet_train --split-csv splits/static_random.csv --epochs 15 --freeze-epochs 2
python evaluate.py --run runs/static_mobilenet_v3_large_static_random_seed0   # adds latency/size

# Exp 3 - robustness
python robustness.py --run runs/static_mobilenet_v3_large_static_random_seed0

# Exp 4 - same model, unseen-signer split (then compare_results computes the gap)
python train.py --task static --arch mobilenet_v3_large --data-root data/multi_signer --split-csv splits/static_signer.csv --epochs 15 --freeze-epochs 2

# Exp 5 - dynamic: LSTM, GRU, and the ablation without a temporal model
python train.py --task dynamic --arch mobilenet_v3_small --rnn lstm --seq-len 16 --data-root data/frames_wlasl100 --split-csv splits/wlasl100.csv --epochs 40 --batch-size 8
python train.py --task dynamic --arch mobilenet_v3_small --rnn gru  ...same...
python train.py --task dynamic --arch mobilenet_v3_small --rnn none ...same...
#   low on GPU memory?  add --freeze-backbone (only the LSTM + head train; much faster)

# Exp 6 - smoothing: raw vs majority vote vs EMA, flicker and delay
python stability.py --run runs/<run>
python stability.py --run runs/<run> --video my_take.mp4 --labels my_take_labels.csv  # real footage

# Exp 7 - live demo
python webcam.py --run runs/static_mobilenet_v3_large_static_random_seed0
python webcam.py --run runs/<dynamic run> --stride 4 --save-video demo.mp4 --log demo.csv

# Results table
python compare_results.py --runs runs --out results
```

**Choosing `--stride` for the dynamic live demo.** The model sees `seq-len` frames per
window. With `--seq-len 16 --stride 4`, the window covers 64 camera frames, about 2.1 s at
30 FPS, which is roughly one sign. If your training clips are shorter or longer, adjust the
stride so the window matches.

## 4. Design decisions (and where they answer the report's gaps)

* **Augmentation only in training.** Evaluation, robustness tests and the webcam use the
  deterministic resize + normalise path (`slr/data.py`).
* **No horizontal flip by default.** It swaps the dominant hand and can change
  direction-dependent signs. `--hflip` turns it on as an explicit experiment.
* **Clip-consistent augmentation.** All frames of a clip get identical random augmentation,
  so augmentation never invents motion. Temporal sampling jitters speed but always keeps
  frame order.
* **Leakage checks.** Split reports list signer overlap, and `--check-duplicates` estimates
  how many test images are near-copies of training images (perceptual hash).
* **Model selection on validation macro-F1**, early stopping, label smoothing, AdamW + cosine
  schedule, seeds saved with every run.
* **Efficient live inference.** For dynamic models, the CNN runs once per sampled frame and
  its features are cached. Only the LSTM/GRU re-runs on the window (`slr/live.py`).
* **Robustness perturbations** are deterministic per sample (and identical across a clip's
  frames). The background test (`--mask-root --background-dir`) needs foreground masks,
  e.g. from a segmentation model or green-screen recordings.
* **`--rnn none` ablation.** This averages frame features, so it cannot use frame order.
  The gap between it and LSTM/GRU is your evidence that temporal modelling matters.

## 5. Project layout

```
slr/            library code
  splits.py       indexing, random / signer-independent splits, leakage checks
  data.py         datasets + transforms (static images, frame sequences)
  video.py        frame extraction, temporal sampling
  models.py       custom CNN, MobileNetV3, EfficientNet-B0, CNN+LSTM/GRU
  engine.py       training loop, prediction, latency benchmark
  evaluation.py   metrics + artefacts for a split
  metrics.py      accuracy, macro-F1, top-5, confusion matrix, per-class report
  perturb.py      robustness perturbations
  smoothing.py    majority vote, EMA, flicker / delay metrics
  live.py         frame-by-frame predictor used by webcam + stability
prepare_static.py  prepare_video.py  train.py  evaluate.py  robustness.py
stability.py  webcam.py  compare_results.py  smoke_test.py
scripts/make_synthetic_data.py   scripts/make_external_csv.py   tests/test_core.py
reports/phase1/   saved figures and metrics from Phase 1
```

## 6. Known limitations / next steps

* The static live demo uses a fixed on-screen box for the hand. A hand detector
  (e.g. MediaPipe Hands) to crop the hand automatically is the natural next step.
* A pose-based baseline (MediaPipe keypoints → GRU) would be a cheap and robust
  comparison for Experiment 5.
* Isolated recognition only. Continuous signing and translation are out of scope, as the
  report states.
