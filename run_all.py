"""Run whole groups of experiments. Runs that are already in the CSV file are skipped,
so it is safe to stop the program and start it again.

  python run_all.py          the final runs of the report (test accuracy) + figures
  python run_all.py tune     choose the learning rates (validation accuracy only)
  python run_all.py sweep    extra experiment: backbone learning rate (validation only)
  python run_all.py steps    extra experiment: short and long training (validation only)
"""

import os
import sys

import pandas as pd

import config
from train import run


def already_done(path, **wanted):
    """Is there already a row in the CSV file with these settings?"""
    if not os.path.exists(path):
        return False
    table = pd.read_csv(path)
    for column, value in wanted.items():
        table = table[table[column] == value]
    return len(table) > 0


def run_if_needed(path, method, images_per_class, seed, head_lr, backbone_lr, use_test,
                  steps=config.TRAIN_STEPS):
    settings = dict(method=method, images_per_class=images_per_class, seed=seed,
                    head_lr=head_lr, backbone_lr=backbone_lr, steps=steps)
    if already_done(path, **settings):
        print("skip (already done):", settings)
    else:
        run(**settings, use_test=use_test, output=path)


def print_averages(table, columns):
    """Mean validation accuracy: one column per label budget and their average."""
    means = table.pivot_table(index=columns, columns="images_per_class", values="val_acc")
    means["average"] = means.mean(axis=1)
    print(means.round(2))


def tune():
    """Try several learning rates for each method and look at VALIDATION accuracy."""
    for images_per_class, seed in config.TUNE_RUNS:
        for lr in config.TUNE_LR_GRID:
            # scratch: one learning rate for the whole network
            run_if_needed(config.TUNING_FILE, "scratch", images_per_class, seed, lr, lr, False)
            # frozen: only the head has a learning rate
            run_if_needed(config.TUNING_FILE, "frozen", images_per_class, seed, lr, 0.0, False)

    table = pd.read_csv(config.TUNING_FILE)
    print_averages(table, ["method", "head_lr"])


def sweep():
    """Fine-tuning with backbone learning rates from very small to much too large.

    The best value is also the one used for fine-tuning in the final runs.
    """
    head_lr = config.LEARNING_RATES["finetune"]["head_lr"]
    for images_per_class, seed in config.SWEEP_RUNS:
        for backbone_lr in config.BACKBONE_LR_SWEEP:
            run_if_needed(config.LR_SWEEP_FILE, "finetune", images_per_class, seed,
                          head_lr, backbone_lr, False)

    table = pd.read_csv(config.LR_SWEEP_FILE)
    print_averages(table, ["backbone_lr"])


def steps():
    """Little or much data combined with short or long training.

    One seed is a complete small experiment, so we can stop after any seed.
    Same seeds and training images as the final runs, but validation accuracy.
    """
    for seed in config.STEPS_SEEDS:
        for number_of_steps in config.STEPS_LIST:
            for images_per_class in config.STEPS_BUDGETS:
                for method in config.METHODS:
                    rates = config.LEARNING_RATES[method]
                    run_if_needed(config.STEPS_FILE, method, images_per_class, seed,
                                  rates["head_lr"], rates["backbone_lr"], False,
                                  steps=number_of_steps)


def final():
    """All methods x all label budgets x all seeds, measured once on the TEST set."""
    for seed in config.SEEDS:
        for images_per_class in config.LABEL_BUDGETS:
            for method in config.METHODS:
                rates = config.LEARNING_RATES[method]
                run_if_needed(config.RESULTS_FILE, method, images_per_class, seed,
                              rates["head_lr"], rates["backbone_lr"], True)

    from make_figures import make_everything
    make_everything()


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "final"
    {"tune": tune, "sweep": sweep, "steps": steps, "final": final}[command]()
