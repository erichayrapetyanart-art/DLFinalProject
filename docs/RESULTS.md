# Results

All numbers come from the CSV files in `results/`. Made on a Tesla T4 GPU: Google Colab, and Kaggle for 41 of the 10,000-step runs.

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

**Second seed at 1500 images per class** (seed 101, added after the rate was chosen): 0.003 gives 97.3 %,
0.01 gives 98.1 % and 1.0 gives 85.3 %. Same shape as before. The table above shows what we knew when we chose.

## 3. Final runs (105 runs, 5 seeds; mean ± standard deviation)

**Test accuracy (%)** for each number of labelled images per class

| Method | 10 | 20 | 30 | 50 | 100 | 500 | 1500 |
|---|---|---|---|---|---|---|---|
| From scratch | 58.2 ± 1.7 | 65.1 ± 2.3 | 67.6 ± 0.6 | 70.9 ± 0.6 | 76.6 ± 0.9 | 86.1 ± 0.2 | 89.5 ± 0.3 |
| Frozen backbone | 78.3 ± 1.9 | 82.9 ± 1.8 | 84.4 ± 1.4 | 86.5 ± 0.7 | 88.4 ± 0.5 | 91.3 ± 0.2 | 91.9 ± 0.3 |
| Fine-tuning | 79.2 ± 2.7 | 85.9 ± 1.0 | 88.5 ± 0.6 | 91.0 ± 0.6 | 93.3 ± 0.5 | 96.4 ± 0.2 | 97.2 ± 0.3 |

**Training accuracy (%)**

| Method | 10 | 20 | 30 | 50 | 100 | 500 | 1500 |
|---|---|---|---|---|---|---|---|
| From scratch | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 98.8 ± 0.1 | 92.6 ± 0.3 |
| Frozen backbone | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.9 ± 0.2 | 98.6 ± 0.5 | 93.4 ± 0.4 | 92.0 ± 0.0 |
| Fine-tuning | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.5 ± 0.1 |

Figure: `results/accuracy_vs_labels.png`

## 4. Three training lengths (test accuracy, %, seeds 0, 1 and 2)
Same experiment, only the number of training steps changes. The learning rates are those tuned for 2000 steps.
The 2000-step rows use 3 of the 5 seeds of section 3, so they differ a little from it.

| Steps | Method | 10 | 20 | 30 | 50 | 100 | 500 | 1500 |
|---|---|---|---|---|---|---|---|---|
| 500 | From scratch | 57.7 ± 2.9 | 64.9 ± 1.1 | 68.5 ± 1.9 | 72.4 ± 0.0 | 76.8 ± 1.1 | 81.1 ± 0.3 | 80.8 ± 0.0 |
| 500 | Frozen backbone | 77.0 ± 1.8 | 81.6 ± 1.5 | 83.7 ± 1.1 | 85.7 ± 1.3 | 87.9 ± 0.7 | 89.6 ± 0.3 | 90.3 ± 0.4 |
| 500 | Fine-tuning | 76.9 ± 2.1 | 84.9 ± 1.1 | 87.8 ± 0.8 | 90.6 ± 0.5 | 92.6 ± 0.5 | 95.4 ± 0.2 | 95.9 ± 0.3 |
| 2000 | From scratch | 57.8 ± 1.9 | 64.1 ± 2.5 | 67.5 ± 0.6 | 70.9 ± 0.6 | 77.1 ± 0.5 | 86.2 ± 0.2 | 89.3 ± 0.2 |
| 2000 | Frozen backbone | 77.6 ± 2.3 | 82.1 ± 1.5 | 83.9 ± 1.3 | 86.5 ± 0.9 | 88.4 ± 0.8 | 91.2 ± 0.0 | 92.1 ± 0.2 |
| 2000 | Fine-tuning | 77.5 ± 2.1 | 85.3 ± 0.5 | 88.2 ± 0.1 | 91.3 ± 0.6 | 93.3 ± 0.7 | 96.3 ± 0.2 | 97.1 ± 0.3 |
| 10,000 | From scratch | 58.3 ± 0.7 | 63.6 ± 2.2 | 66.7 ± 0.6 | 70.5 ± 0.4 | 75.9 ± 0.9 | 87.6 ± 0.5 | 94.2 ± 0.2 |
| 10,000 | Frozen backbone | 77.9 ± 2.5 | 82.2 ± 1.5 | 84.0 ± 1.3 | 86.4 ± 0.9 | 88.2 ± 0.4 | 91.4 ± 0.1 | 92.8 ± 0.2 |
| 10,000 | Fine-tuning | 78.2 ± 2.1 | 85.9 ± 0.8 | 88.8 ± 0.2 | 91.6 ± 0.8 | 93.6 ± 0.4 | 96.8 ± 0.1 | 97.6 ± 0.1 |

Figure: `results/training_lengths.png`. Rows: `results/results_lengths.csv` (126 runs; 85 on Colab, 41 on Kaggle, all on a Tesla T4).

**Older rows, not used in the report:** `results/steps.csv` (500 and 10,000 steps at 10, 100 and 1500 images, validation
accuracy only) and `results/longer_training.csv` (one seed). They give the same picture.

## 5. Interpretation

**Does pretraining stop being necessary?** Not within our range. Fine-tuning leads training from scratch by
21.0 points at 10 images per class and by 7.8 points at 1500 (2000 steps). With 1500 images the lead is 15.1 points after 500 steps,
7.8 after 2000 and 3.4 after 10,000 (section 4): it shrinks with more training, but does not disappear. From 50 images on the gap shrinks, so a crossing may exist beyond 1500,
but we did not measure one.

**When does fine-tuning overtake the frozen backbone?** At 10 to 20 images per class. At 10 there is no clear winner
(79.2 and 78.3 %; fine-tuning is ahead in 3 of 5 seeds). At 20 it leads by 3.0 points and in 5 of 5 seeds.
With 500 and 10,000 steps it is the same: about equal at 10, and fine-tuning ahead in all 3 seeds from 20 on.

**When does training from scratch pass the frozen backbone?** Only with much data *and* long training: with 10,000 steps, between
500 images per class (87.6 and 91.4 %, still behind) and 1500 (94.2 and 92.8 %, ahead in all 3 seeds). With 500 or 2000 steps it never does.

**Is training from scratch short of data or short of time?**
- *Little data (10 to 100 per class): short of data.* It fits its training images almost completely after 500 steps, and 20 times more
  steps change little (57.7 to 58.3 % at 10, 76.8 to 75.9 % at 100).
- *Much data (1500 per class): short of time.* It rises from 80.8 to 94.2 %.
- *More labels help only if there is time to use them.* From 500 to 1500 images it changes by -0.3 points with 500 steps, 3.1 with 2000
  and 6.5 with 10,000.
- *Pretraining saves time.* At 1500 per class, 500 steps of fine-tuning (95.9 %) beat 10,000 steps from scratch (94.2 %).

**What pretraining is worth in labels.** Fine-tuning with 50 images per class (91.0 %) beats training from scratch
with 1500 (89.5 %): 30 times fewer labels.

**Why**
- *From scratch overfits with few labels:* 100 % on training images, 58.2 % on test images at 10 per class.
- *The frozen backbone underfits with many labels:* 92.0 % training and 91.9 % test at 1500. Only 5,130 weights are
  trained, so the features cannot adapt.
- *Fine-tuning can adapt the features,* but needs enough examples to know how.
- *A too large backbone rate destroys the pretrained weights* (section 2).

**Be careful with**
- "Frozen beats scratch at 1500" is only true for 2000 steps. With 10,000 steps scratch is ahead (section 4).
  The main conclusion (fine-tuning is best) holds in both cases.
- Images are 64 x 64, the backbone was pretrained on 224 x 224.
- The random split may put neighbouring pieces of one region into training and test.
- Section 2 uses only two seeds, section 4 three. In section 4 the learning rates are the ones tuned for 2000 steps.
- Sections 1 and 2 are validation accuracy, sections 3 and 4 are test accuracy: do not mix the numbers.
