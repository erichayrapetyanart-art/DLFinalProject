# Plan

Status: all experiments finished on 2026-12-24. See RESULTS.md for numbers and interpretation.

## The question
*At how many labelled examples per class does a pretrained backbone stop being necessary, and
when does fine-tuning overtake a frozen backbone?*

## The experiment in one picture
```
EuroSAT, 10 classes of satellite photos, 64 x 64 pixels
   |
   |-- test set        300 per class, always the same, used once at the end
   |-- validation set  100 per class, always the same, used to choose learning rates
   '-- training pool   we pretend that only 10 / 20 / 30 / 50 / 100 / 500 / 1500 per class have labels
            |
            |-- scratch    random weights,   train everything
            |-- frozen     ImageNet weights, train only the new head
            '-- finetune   ImageNet weights, train everything, small learning rate for the backbone
```
3 methods x 7 label budgets x 5 seeds = **105 final runs** with 2000 steps,
repeated with 500 and with 10,000 steps (3 seeds each, 126 more runs).

## Decisions and reasons
| Decision | Reason |
|---|---|
| ResNet-18 | Named in the assignment, small, easy to explain |
| Own split (no official one exists) | EuroSAT comes without a test split; ours has a fixed seed |
| Same number of images per class in val and test | Plain accuracy is then fair to all classes |
| Budgets 500 and 1500 added to 10, 50, 100 | To look for the point where pretraining stops being necessary |
| Budgets 20 and 30 added later (23 December) | The first 45 runs put the crossing between 10 and 50; no setting was changed |
| Same number of **steps** in every run | "Same training budget" for all methods. With equal epochs, the 10-image runs would get almost no updates |
| 2000 steps, batch size 64 | With 1000 steps "from scratch" was clearly not finished (see PROGRESS.md) |
| Everything repeated with 500 and 10,000 steps (added 23 December) | The order of "scratch" and "frozen" depended on the training length. All lengths are reported, no setting was changed |
| SGD with momentum 0.9, cosine schedule | Classic choice for ResNet, and 4 x cheaper per update than AdamW on this GPU |
| Images stay 64 x 64 | Fast. Cost: ImageNet networks were trained on 224 x 224, so the frozen features are not at their best (a limitation) |
| Flips as augmentation for all methods | A satellite photo has no "up"; same treatment for everybody |
| No "best epoch" selection | We always report the last step. Simple, and nobody gets an advantage |
| Learning rates tuned on validation, other seeds | The test set stays clean |
| Frozen backbone stays in `eval()` mode | Otherwise BatchNorm statistics change and it is not really frozen |

## Extra experiments
1. **Backbone learning rate too large** (suggested in the topic): fine-tune with rates from 0.0001 to 1.0.
2. **Training length:** the main experiment with 500, 2000 and 10,000 steps, all label budgets, on the test set.
   Is "scratch" short of data or short of time?
3. **Larger label budgets** (500 and 1500), which the topic does not require.

## Where we run it
Google Colab with a free Tesla T4 GPU (about 8 times faster than this Mac, same accuracy).
Kaggle (also a free T4) did 41 of the 10,000-step runs, after the free GPU limit of Colab was reached.
The Mac (AMD Radeon Pro 5300M) is the backup.

## Requirement checklist
| # | Requirement | Where |
|---|---|---|
| 1 | One question, first and last paragraph | report |
| 2 | Baseline, same data / architecture / budget | `scratch` method, `run_all.py` |
| 3 | Validation for settings, test once | `data.py`, `train.py` (`use_test`) |
| 4 | At least 2 seeds, mean and spread | 5 seeds (seeds 3 and 4 added on 23 December) |
| 5 | Fixed config, one command | `config.py`, `python run_all.py` |
| 6 | PyTorch | all |
| 7 | README, download script, options, CSV | `README.md`, `download_data.py`, `train.py`, `results/` |
| 8 | Sources cited, core written by the student | README, `methods.py` |
| 9-11 | Report 2-4 pages, table, figure, discussion, limitation | `report/report.pdf` |
| 12 | Extra experiment | learning-rate sweep, training length, larger budgets |
