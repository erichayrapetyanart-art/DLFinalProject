"""All settings of the project in one place.

Every other file imports its numbers from here, so nothing is hidden.
"""

# ---------- data ----------
DATA_URL = "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1"
DATA_MD5 = "f46e308c4d50d4bf32fedad2d3d62f3b"  # fingerprint of the correct file
DATA_FOLDER = "data"

NUM_CLASSES = 10
TEST_PER_CLASS = 300   # 3000 test images in total
VAL_PER_CLASS = 100    # 1000 validation images in total
SPLIT_SEED = 12345     # the split is the same for every run, whatever the run's seed

# ---------- experiment ----------
METHODS = ["scratch", "frozen", "finetune"]
LABEL_BUDGETS = [10, 20, 30, 50, 100, 500, 1500]   # labelled training images per class
SEEDS = [0, 1, 2, 3, 4]

# ---------- training (the same for every method) ----------
TRAIN_STEPS = 2000     # number of weight updates in every run
BATCH_SIZE = 64
MOMENTUM = 0.9         # SGD with momentum
WEIGHT_DECAY = 1e-4

# ---------- learning rates (chosen on the validation set, see docs/RESULTS.md) ----------
# head_lr:     learning rate of the new last layer
# backbone_lr: learning rate of everything before the last layer
LEARNING_RATES = {
    "scratch":  {"head_lr": 0.01,  "backbone_lr": 0.01},
    "frozen":   {"head_lr": 0.003, "backbone_lr": 0.0},
    "finetune": {"head_lr": 0.01,  "backbone_lr": 0.003},
}

# ---------- tuning and the learning-rate experiment ----------
# Pairs (images per class, seed). Seeds 100 and 101 are never used for the final results.
# Two very different budgets, so that the chosen rate is fair for little and for much data.
TUNE_RUNS = [(100, 100), (100, 101), (1500, 100)]
TUNE_LR_GRID = [0.001, 0.003, 0.01, 0.03, 0.1]
# The sweep has one more seed at 1500. It was added after the rates were chosen.
SWEEP_RUNS = TUNE_RUNS + [(1500, 101)]
BACKBONE_LR_SWEEP = [0.0001, 0.001, 0.003, 0.01, 0.03, 0.1, 1.0]

# ---------- main result with other training lengths (test accuracy) ----------
LENGTH_STEPS = [500, 10000]    # the final runs have TRAIN_STEPS = 2000
LENGTH_SEEDS = [0, 1, 2]
# The most informative budgets first, in case we have to stop early.
LENGTH_BUDGETS = [1500, 500, 100, 10, 50, 30, 20]

# ---------- output ----------
RESULTS_FILE = "results/results.csv"    # final runs: test accuracy
LENGTH_FILE = "results/results_lengths.csv"  # the same with 500 and 10,000 steps
TUNING_FILE = "results/tuning.csv"      # tuning runs: validation accuracy only
LR_SWEEP_FILE = "results/lr_sweep.csv"  # extra experiment: validation accuracy only
