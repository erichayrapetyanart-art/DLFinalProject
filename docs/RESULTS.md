# Results

All numbers come from the CSV files in `results/`. Made on Google Colab, Tesla T4.

## 1. Choice of the learning rates (validation accuracy, %)
Budget 100: mean of seeds 100 and 101. Budget 1500: seed 100. We take the best average of the two budgets.

| Rate | scratch, 100 | scratch, 1500 | average | frozen, 100 | frozen, 1500 | average |
|---|---|---|---|---|---|---|
| 0.001 | 77.55 | 83.1 | 80.32 | 87.65 | 90.9 | 89.28 |
| 0.003 | 76.20 | 87.2 | 81.70 | 88.05 | 92.0 | **90.02** |
| 0.01 | 76.55 | 89.1 | **82.82** | 87.75 | 91.7 | 89.72 |
| 0.03 | 75.50 | 88.9 | 82.20 | 87.50 | 90.9 | 89.20 |
| 0.1 | 76.10 | 84.1 | 80.10 | 87.65 | 90.6 | 89.12 |

Chosen: scratch 0.01, frozen head 0.003.

## 2. Extra experiment: backbone learning rate in fine-tuning (validation accuracy, %)
The head rate is always 0.01.

| Backbone rate | 100 per class | 1500 per class | average |
|---|---|---|---|
| 0.0001 | 87.85 | 92.8 | 90.32 |
| 0.001 | 91.70 | 96.8 | 94.25 |
| **0.003 (chosen)** | 94.30 | 97.4 | 95.85 |
| 0.01 (same as the head) | 94.05 | 97.8 | 95.93 |
| 0.03 | 92.90 | 97.8 | 95.35 |
| 0.1 | 80.75 | 93.3 | 87.02 |
| 1.0 | 78.25 | 86.0 | 82.12 |

- **Chosen: 0.003.** 0.01 is 0.08 points better on average, which is far less than the difference between
  seeds. The assignment asks for a backbone rate *smaller* than the head rate, so we take the best rate below 0.01.
- **Too large a rate destroys the pretrained weights:** at 1.0 with 100 images per class, fine-tuning gets
  78.25 %, about the level of training from scratch (76.55 %), and below the frozen backbone (88.05 %).
- **Too small a rate** hardly changes the backbone: at 0.0001 fine-tuning is at the level of the frozen backbone.

## 3. Final runs (45 runs, seeds 0, 1, 2; mean ± standard deviation)

**Test accuracy (%)** for each number of labelled images per class

| Method | 10 | 50 | 100 | 500 | 1500 |
|---|---|---|---|---|---|
| From scratch | 57.8 ± 1.9 | 70.9 ± 0.6 | 77.1 ± 0.5 | 86.2 ± 0.2 | 89.3 ± 0.2 |
| Frozen backbone | 77.6 ± 2.3 | 86.5 ± 0.9 | 88.4 ± 0.8 | 91.2 ± 0.0 | 92.1 ± 0.2 |
| Fine-tuning | 77.5 ± 2.1 | 91.3 ± 0.6 | 93.3 ± 0.7 | 96.3 ± 0.2 | 97.1 ± 0.3 |

**Training accuracy (%)**

| Method | 10 | 50 | 100 | 500 | 1500 |
|---|---|---|---|---|---|
| From scratch | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 98.8 ± 0.1 | 92.3 ± 0.1 |
| Frozen backbone | 100.0 ± 0.0 | 99.8 ± 0.2 | 98.6 ± 0.8 | 93.3 ± 0.5 | 92.0 ± 0.0 |
| Fine-tuning | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.5 ± 0.1 |

Figure: `results/accuracy_vs_labels.png`

## 4. Check: five times longer training (1500 images per class, seed 100, validation accuracy, %)

| Method | 2000 steps | 10,000 steps |
|---|---|---|
| From scratch | 89.1 | 93.4 |
| Frozen backbone | 92.0 | 91.9 |
| Fine-tuning | 97.4 | 98.8 |

This check was made *after* the final runs, on validation data only. No setting was changed because of it.

## 5. Interpretation

**Does pretraining stop being necessary?** Not within our range. Fine-tuning leads training from scratch by
19.8 points at 10 images per class and by 7.8 points at 1500. From 50 images on the gap shrinks, so a crossing may exist beyond 1500,
but we did not measure one.

**When does fine-tuning overtake the frozen backbone?** Between 10 and 50 images per class. At 10 they are equal
(77.5 and 77.6 %, with a spread of about 2 points); at 50 fine-tuning leads by 4.8 points.

**What pretraining is worth in labels.** Fine-tuning with 50 images per class (91.3 %) beats training from scratch
with 1500 (89.3 %): 30 times fewer labels.

**Why**
- *From scratch overfits with few labels:* 100 % on training images, 57.8 % on test images at 10 per class.
- *The frozen backbone underfits with many labels:* 92.0 % training and 92.1 % test at 1500. Only 5,130 weights are
  trained, so the features cannot adapt.
- *Fine-tuning can adapt the features,* but needs enough examples to know how.
- *A too large backbone rate destroys the pretrained weights* (section 2).

**Be careful with**
- "Frozen beats scratch at 1500" is only true for 2000 steps. With 10,000 steps scratch is ahead (93.4 and 91.9 %).
  The main conclusion (fine-tuning is best) holds in both cases.
- Images are 64 x 64, the backbone was pretrained on 224 x 224.
- The random split may put neighbouring pieces of one region into training and test.
- Sections 2 and 4 use only one or two seeds.
