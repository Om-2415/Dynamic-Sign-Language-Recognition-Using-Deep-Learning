# Phase 2: transfer learning, robustness and efficiency

Static letters, 27 classes (ASL Alphabet without J and Z). Every configuration trained with 3 seeds (0, 1, 2).
Accuracy is measured on the **independent external test set** (810 photos from other people and places),
because 92.4% of the random-split test images are near-duplicates of training images (dHash check) and every
model scores ≈100% there.

## Accuracy, size and speed

| Model | External accuracy | Macro-F1 | Params | Size | CPU latency | Mac GPU (MPS) |
|---|---|---|---|---|---|---|
| **MobileNetV3-Large + robust aug** | **0.762 ± 0.004** | 0.739 | 3.00 M | 11.5 MB | 43.0 ms | 5.9 ms |
| EfficientNet-B0 | 0.744 ± 0.017 | 0.720 | 4.04 M | 15.6 MB | 89.1 ms | 7.1 ms |
| EfficientNet-B0 + robust aug | 0.731 ± 0.025 | 0.709 | 4.04 M | 15.6 MB | 89.9 ms | 7.1 ms |
| MobileNetV3-Large | 0.716 ± 0.007 | 0.690 | 3.00 M | 11.5 MB | 44.0 ms | 5.8 ms |
| Custom CNN (scratch, Phase 1) | 0.409 ± 0.032 | 0.409 | 1.18 M | 4.5 MB | 8.3 ms | 2.1 ms |

Latency: one image (batch 1), median of 50 runs after 10 warm-up runs.

## Robustness (largest accuracy drop, seed-0 models, percentage points)

| Perturbation | Custom CNN | MobileNetV3-L | EfficientNet-B0 | MobileNetV3-L + robust | EfficientNet-B0 + robust |
|---|---|---|---|---|---|
| Noise | 36.2 | 57.1 | **97.9** | 0.5 | 0.4 |
| Scale | 15.5 | 16.0 | 16.8 | 11.8 | 10.8 |
| Contrast | 19.7 | 0.1 | 0.0 | 0.1 | 0.1 |
| Rotation | 13.8 | 4.4 | 5.1 | 4.7 | 4.0 |
| Brightness | 7.9 | 5.0 | 3.8 | 4.3 | 4.3 |
| Low resolution | 5.6 | 4.6 | 5.2 | 1.2 | 1.7 |
| Occlusion | 3.4 | 5.9 | 3.6 | 5.9 | 3.8 |
| Blur | 1.1 | 1.2 | 2.1 | 0.3 | 0.4 |
| Translation | 0.4 | 0.6 | 0.4 | 0.5 | 0.5 |

Robust augmentation = standard augmentation + zoom 0.6–1.3 + Gaussian noise (σ up to 0.12, probability 0.5).

## Findings

* Transfer learning beats the scratch CNN by 31–35 points on new photos.
* Robust augmentation improves MobileNetV3-Large consistently (0.716 → 0.762; the seed ranges do not overlap)
  and removes the noise collapse of both pretrained models.
* MobileNetV3-Large + robust augmentation is the best model: highest accuracy, lowest seed variance and half
  the CPU latency of EfficientNet-B0. It is the letter model in the demo.
* Common confusions: V→K, N→M, S→I/E (similar hand shapes).

## Reproduce

```bash
bash scripts/run_phase2.sh
python compare_results.py --runs runs --out results
```

Figures in this folder are copied from `runs/` (robustness curves and the external confusion matrix).
