# Progress diary (newest first)

## 2026-12-24 (04:30): all three training lengths complete
The 41 runs on Kaggle finished without errors. `results/results_lengths.csv` now has all 126 rows (no duplicates), 3 seeds per length.
What we expected (written on 23 December) came true:

- Fine-tuning is best from 20 images per class on, at every length and in every seed. At 10 it is about equal to frozen.
- Scratch passes frozen only with 10,000 steps, between 500 (87.6 and 91.4 %) and 1500 images per class (94.2 and 92.8 %).
- With few labels, longer training changes little.

New: at 1500 images per class the lead of fine-tuning over scratch shrinks from 15.1 to 7.8 to 3.4 points as training gets longer.
Report, README, `RESULTS.md` and `PLAN.md` are updated. Next: the owner sends the project; exam in January.

## 2026-12-24 (02:10): the 41 missing runs moved to Kaggle
Kaggle has its own free GPU allowance and the same GPU type (2 x Tesla T4), so seeds 1 and 2 run at the same time, about 2 hours.
Same code, settings and saved rows as on Colab. Check runs first, validation accuracy:

| Run | Colab | Kaggle |
|---|---|---|
| Frozen, 10 per class, seed 0, 2000 steps | 79.6 | 79.6 |
| Fine-tuning, 100 per class, seed 0, 500 steps | 92.6 | 91.7 |

The second difference (0.9 points) is as large as between two Colab runs with the same seed (up to 1.0 for fine-tuning).

## 2026-12-24 (01:45): Colab stopped, GPU limit reached
Colab disconnected at about 00:33 and now refuses a GPU ("usage limits in Colab"). Saved in `results/results_lengths.csv`: all 63 runs
with 500 steps, and with 10,000 steps the complete seed 0 plus one run of seed 1 (85 of 126 rows). Missing: 41 runs, about 3.5 hours.

- First complete curve (10,000 steps, seed 0): scratch is behind frozen at 500 images per class (87.2 and 91.4 %) and ahead at 1500 (94.0 and 92.8 %).
- Plan: try Colab again later on 24 December. If there is no GPU in time, use the complete seed only and say so in the report.
- Draft, not final: `make_figures.py` (`plot_lengths`), `report/`. The command `run_all.py steps` was removed because `lengths` covers it;
  its rows stay in `results/steps.csv` (validation accuracy, 3 seeds).

## 2026-12-23 (evening): the main experiment again with 500 and 10,000 steps, on Colab
Question: does the effect of the sample size depend on the training length? So far 500 and 10,000 steps were measured at three
budgets and on validation only. New command `python run_all.py lengths`: 2 lengths x 7 budgets x 3 methods x 3 seeds
= 126 runs, **test** accuracy, about 2 hours per seed, rows in `results/results_lengths.csv`.

Rules written down before seeing any of these results:
- All three training lengths are reported, whichever looks better. No setting changes; the learning rates are those tuned for 2000 steps.
- One seed is a complete curve. Only complete seeds are used. The comparison with 2000 steps uses the same seeds.
- Expected, from the validation runs: fine-tuning is best from 20 images on; "scratch" passes "frozen" somewhere between
  100 and 1500 images per class; below that, longer training changes little.

## 2026-12-23: more experiments started on Colab (Tesla T4)
Reason: with 10,000 steps "scratch" beat "frozen" at 1500 images per class, so the answer depends on the
training length. Until now we had checked this at one budget with one seed.

The work is split into blocks, most valuable first. We can stop after any block and still have a complete result.

| Block | What | Set | New runs |
|---|---|---|---|
| 1 | Budgets 20 and 30, seeds 0-2: where exactly does fine-tuning overtake frozen? | test | 18 |
| 2 | 500 and 10,000 steps at 10, 100 and 1500 images per class, seeds 0-2 | validation | 54 |
| 3 | Backbone learning rate at 1500 images per class, second seed (101) | validation | 7 |
| 4 | Optional: seeds 3 and 4 for the main result | test | 42 |

**Block 1 finished.** Fine-tuning overtakes the frozen backbone between **10 and 20** images per class: at 10 they are
equal, at 20 fine-tuning is ahead in all three seeds (85.3 and 82.1 % on average).

**Block 2 finished** (`results/steps.csv`, `results/steps.png`). As guessed: with 10 and 100 images per class more steps do not help
scratch, with 1500 it rises from 80.0 to 94.3 % and passes the frozen backbone (92.1 %).

**Block 3 finished** (`results/lr_sweep.csv`). The second seed has the same shape as the first.

**Changed files:** `run_all.py steps` replaces the old one-seed command `longer`; new figure in `make_figures.py`; report, README and the
other docs updated.

**Block 4 finished.** Seeds 3 and 4 are complete and both are included, so the main result now has 5 seeds (105 runs).
All conclusions hold. One statement became more careful: at 10 images per class fine-tuning is ahead in 3 of 5 seeds,
so there is no clear winner there; from 20 on it is ahead in every seed.

Rules written down before seeing any of these results:
- No setting changes, whatever comes out. The learning rates were tuned for 2000 steps and stay the same.
- A seed of block 4 is used only if it is complete, and then it is always reported, better or worse.
- Expected for block 2 (a guess): long training helps scratch only when there is much data.

## 2026-12-23: prepared for sharing on GitHub
- README: step-by-step installation and a quick test with the expected number.
- `requirements.txt` now chooses the right PyTorch version for Intel Macs by itself.

## 2026-12-20: all experiments finished, report written
**The process from start to end**
1. Plan, code, data split; GPU and CPU compared, evaluation bug on the Mac GPU found and fixed.
2. Pilot runs to choose 2000 steps, batch size 64 and SGD (validation set).
3. Colab tested against the Mac: same accuracy, about 8 times faster. Moved everything there.
4. Tuning: 30 runs. Backbone learning-rate experiment: 21 runs. Learning rates fixed.
5. Final runs: 45, first and only use of the test set.
6. Check with 10,000 steps: 3 runs, validation set only, because scratch reached only 92.3 % on its
   own training images at 1500 per class. It showed that part of its gap was training time.
7. `report/report.pdf`, built from the CSV files.

The CSV rows were copied from the notebook output. The table computed from them is identical to the
table that Colab printed.

## 2026-12-20: learning rates chosen, final runs started on Colab
- Tuning (30 runs) and the backbone learning-rate experiment (21 runs) finished, see `RESULTS.md`.
- Chosen on validation: scratch 0.01; frozen head 0.003; fine-tuning head 0.01 and backbone 0.003.
- Tuning at 1500 images per class mattered: with 100 images only we would have chosen 0.001 for scratch
  and lost 6 points at 1500 (83.1 % instead of 89.1 %).
- The 45 final runs are the first use of the test set. **From here on no setting may be changed.**

## 2026-12-20: switched to Google Colab (Tesla T4, torch 2.14)
- Test passed (100 images per class, seed 100, rate 0.003, validation): scratch 77.0 % on Colab and
  76.3 % on the Mac; frozen 88.2 % on both. Time: 81 s instead of 691 s, and 20 s instead of 134 s.
- Mac runs stopped. Their rows are kept in `results/mac_check/` only as a correctness check;
  they are not used in the report.
- Everything (tuning, sweep, final runs) is repeated on Colab. Google Drive is not needed: the work
  fits in one session and every row is printed in the notebook.

## 2026-12-20: preparing a move to Google Colab
- `colab.ipynb` contains all code files, so it works without GitHub. It is generated by
  `make_colab_notebook.py`: run that again after every code change, never edit the code in the notebook.
- The Mac keeps training until Colab is proven to work. Test: the two runs of notebook section 5 should
  give about the Mac's validation accuracy (scratch 76.3 %, frozen 88.2 %).
- If we switch, tuning, sweep and final runs are ALL repeated on Colab, so that one kind of device
  produced every number. Never mix `mps` and `cuda` rows in one CSV file.

## 2026-12-20: tuning extended
- First tuning (100 images per class, 2 seeds, validation): both "scratch" (76.7 %) and "frozen"
  (88.1 %) were best at 0.003, the smallest rate tried. So 0.001 is added to the grid.
- The rates are now also tried with 1500 images per class: "scratch" might need another rate when
  it has much data, and that is where the answer to our question is decided.
- We take the rate with the best average over the two budgets (100 and 1500).
- The head rate hardly matters for "frozen" (87.4 to 88.1 %), so fine-tuning keeps a fixed head rate of 0.01
  and only its backbone rate is searched.
- The test set has not been used yet.

## 2026-12-19: project set up
**Done**
- Plan, docs, and all the code except the report.
- EuroSAT downloaded (27,000 images, checksum verified) and split: 300 test + 100 validation images
  per class, the rest is the training pool (1600 to 2600 per class).
- Checked: train / validation / test do not overlap; the frozen backbone does not change at all
  during training (0 of its 120 stored tensors changed), fine-tuning changes all of them.

**Problem found and solved: the Mac GPU gave wrong accuracies**
- The same frozen model scored 38.6 % on the GPU and 78.5 % on the CPU.
- Training was correct (final head weights equal up to 0.0000001). The *evaluation* was wrong:
  PyTorch 2.2 on the AMD GPU returns wrong values when a slice of an integer tensor that lies on
  the GPU (`images[250:500]`) is converted with `.float()`.
- Fix: cut the batch on the CPU, then move it to the GPU (`accuracy` in `train.py`).
- After the fix: 85.8 % (GPU) and 85.7 % (CPU) for the same fine-tuning run.

**Decided: 2000 training steps, batch size 64** (pilot runs, validation accuracy only, AdamW 0.001,
from scratch, 1500 images per class, seed 100)
- 1000 steps: 88.2 %; 2000 steps: 92.8 %; 2000 steps with batch size 32: 87.5 %.
- With too few steps "from scratch" is not trained to the end and pretraining would look better than it is.

**Decided: SGD with momentum instead of AdamW.** Measured on this GPU: the optimizer step takes 43 ms
instead of 183 ms. It is also the classic optimizer for ResNet.

**Where to run: decided to use this Mac.** No login needed, about 200 images per second
for full training. Kaggle / Colab stay as plan B.
