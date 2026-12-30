# Phase 4: more training data and live word recognition

## Training with ASL Citizen

Two new training sets, same pose models and settings as Phase 3:

* **aslcitizen98**: ASL Citizen's official training split for the 98 WLASL-100 words it contains.
* **combined98**: WLASL-100 and ASL Citizen training data together.

All rows below are tested on the **same 1,705 ASL Citizen clips from 11 unseen signers** as the Phase 3
cross-dataset test. Top-1 accuracy, mean ± std over 3 seeds (macro-F1 in brackets).

| Training data | Pooling (none) | BiGRU | BiLSTM |
|---|---|---|---|
| WLASL-100 only (Phase 3) | 0.505 ± 0.012 | 0.408 ± 0.033 | 0.311 ± 0.029 |
| ASL Citizen train | 0.887 ± 0.002 (0.884) | 0.860 ± 0.012 (0.853) | 0.838 ± 0.003 (0.827) |
| **WLASL-100 + ASL Citizen** | **0.902 ± 0.000 (0.901)** | 0.878 ± 0.014 (0.873) | 0.851 ± 0.003 (0.844) |

The combined models were also scored on WLASL-100's own test split (100 clips):

| Model | WLASL-only training (Phase 3) | Combined training | Top-5 | Macro-F1 |
|---|---|---|---|---|
| Pooling (none) | 0.643 | **0.790 ± 0.017** | 0.910 | 0.784 |
| BiGRU | 0.607 | 0.770 ± 0.030 | 0.923 | 0.754 |
| BiLSTM | 0.533 | 0.747 ± 0.021 | 0.910 | 0.732 |

## Findings

* Training on webcam videos from many signers raised unseen-signer accuracy from 50.5% to 90.2%, the largest
  gain in the project. Adding WLASL on top of ASL Citizen helps every model by 1.3–1.8 points.
* The extra signers also improved WLASL's own test score by 14–21 points.
* More data narrows the gap between pooling and the recurrent models (GRU: 9.7 → 2.4 points; LSTM:
  19.4 → 5.1 points) but does not reverse it. Pooling remains the most accurate, the most stable across seeds
  and about 10× smaller.
* Compared with published WLASL-100 systems (I3D 65.89%, SPOTER 63.18%), 79.0% is higher, but it uses
  additional training data, so it is not a like-for-like comparison.

## Live word recognition

The demo app (`python demo/app.py`) has a **Words live** tab: MediaPipe tracks the hands and body in every
webcam frame on the laptop; recording starts when the hands come up and stops when they go down (or press
*Record 3 seconds*), and the best combined model shows its top-5 words and types the word.

## Reproduce

```bash
bash scripts/run_phase4_aslcitizen.sh
python compare_results.py --runs runs --out results
```
