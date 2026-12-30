# Phase 3: word signs and unseen signers

100 ASL words from WLASL-100. Only 1,013 of the 2,038 listed videos are still online; the official split is
kept (748 train / 165 val / 100 test clips; 72 words appear in the test split). Mean ± std over 3 seeds.

## RGB frames vs pose keypoints (WLASL-100 test split)

| Input | Temporal model | Top-1 | Macro-F1 | Top-5 | Params | CPU latency per clip |
|---|---|---|---|---|---|---|
| RGB frames (MobileNetV3-L) | LSTM | 0.04 | 0.025 | 0.12 | 4.25 M | 838 ms |
| RGB frames (MobileNetV3-L) | GRU | 0.09 | 0.065 | 0.25 | 3.93 M | 839 ms |
| RGB frames (MobileNetV3-L) | none | 0.10 | 0.081 | 0.27 | 3.07 M | 839 ms |
| Pose keypoints | BiLSTM | 0.533 ± 0.040 | 0.497 | 0.817 | 1.65 M | 1.0 ms |
| Pose keypoints | BiGRU | 0.607 ± 0.021 | 0.581 | 0.830 | 1.28 M | 0.9 ms |
| **Pose keypoints** | **none (mean + max pooling)** | **0.643 ± 0.035** | **0.632** | **0.850** | 0.14 M | 0.06 ms |

RGB models: 1 run each. Pose latency excludes MediaPipe keypoint extraction.

Keypoints: MediaPipe HandLandmarker + PoseLandmarker, 55 points per frame (13 upper-body + 2 × 21 hand),
normalised to the shoulders; 306 features per frame (positions, hand shape, hand flags, velocity), 32 frames
per clip. Extraction: 1,013 clips in about 9 minutes; body found in 100% of frames, a hand in 67%.

## Unseen signers: ASL Citizen (no retraining)

The WLASL-trained models tested on ASL Citizen's official test split: 1,705 clips of 98 of the 100 words,
11 signers who are not in WLASL, filmed on their own webcams.

| Pose model | WLASL-100 top-1 | ASL Citizen top-1 | ASL Citizen top-5 | Accuracy kept |
|---|---|---|---|---|
| none (pooling) | 0.643 | **0.505 ± 0.012** | 0.763 | 79% |
| BiGRU | 0.607 | 0.408 ± 0.033 | 0.686 | 67% |
| BiLSTM | 0.533 | 0.311 ± 0.029 | 0.607 | 58% |

All numbered gloss variants in ASL Citizen are counted (e.g. four signs glossed COOL), so these numbers are a
lower bound.

## Comparison with published WLASL-100 results

Pose-GRU 46.51%, Pose-TGCN 55.43%, I3D 65.89% (Li et al., WACV 2020); SPOTER 63.18% (Bohacek and Hruz,
WACVW 2022). Not directly comparable: half the videos are missing and the test split differs.

## Findings

* Keypoints beat RGB frames by about 50 points on the same data.
* With about 7.5 training clips per word, order-free pooling ≥ BiGRU > BiLSTM. On unseen signers the
  recurrent models lose more accuracy (−20 and −22 points vs −14).

## Reproduce

```bash
bash scripts/run_phase3_wlasl.sh        # RGB baseline
bash scripts/run_phase3_pose.sh         # keypoint models
bash scripts/run_aslcitizen_test.sh     # unseen-signer test
```
