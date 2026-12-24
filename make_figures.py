"""Read the CSV files and make the figures and the result tables.

Run:  python make_figures.py
"""

import os

import matplotlib

matplotlib.use("Agg")  # draw into files, no window needed
import matplotlib.pyplot as plt
import pandas as pd

import config
from data import load_dataset

NAMES = {"scratch": "From scratch", "frozen": "Frozen backbone", "finetune": "Fine-tuning"}
COLORS = {"scratch": "#257de0", "frozen": "#f47230", "finetune": "#00b894"}
MARKERS = {"scratch": "o", "frozen": "s", "finetune": "^"}

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e8e8e8",
                     "figure.dpi": 200})


def summarize(table, group_columns, value):
    """Mean and standard deviation over the seeds."""
    return table.groupby(group_columns)[value].agg(["mean", "std"]).reset_index()


def plot_accuracy_vs_labels(results):
    """Main figure: test accuracy against labels per class, one line per method."""
    summary = summarize(results, ["method", "images_per_class"], "test_acc")
    figure, axis = plt.subplots(figsize=(6.4, 4))
    for method in config.METHODS:
        part = summary[summary["method"] == method]
        axis.errorbar(part["images_per_class"], part["mean"], yerr=part["std"], capsize=3,
                      linewidth=2, markersize=7, marker=MARKERS[method],
                      color=COLORS[method], label=NAMES[method])
    axis.set_xscale("log")  # the budgets grow 10, 50, 100, 500, 1500
    axis.set_xticks(config.LABEL_BUDGETS, [str(b) for b in config.LABEL_BUDGETS])
    axis.minorticks_off()
    axis.set_xlabel("Labelled training images per class (logarithmic scale)")
    axis.set_ylabel("Test accuracy (%)")
    axis.legend(frameon=False, loc="lower right")
    figure.tight_layout()
    figure.savefig("results/accuracy_vs_labels.png")
    plt.close(figure)


def plot_lr_sweep(sweep, tuning):
    """Extra experiment: validation accuracy against the backbone learning rate.

    One panel for each label budget that was used for tuning.
    """
    budgets = sorted(sweep["images_per_class"].unique())
    figure, axes = plt.subplots(1, len(budgets), figsize=(8, 3.6), sharey=True)
    for axis, budget in zip(axes, budgets):
        fine = sweep[sweep["images_per_class"] == budget].groupby("backbone_lr")["val_acc"].mean()
        axis.plot(fine.index, fine.values, linewidth=2, markersize=7, marker=MARKERS["finetune"],
                  color=COLORS["finetune"], label=NAMES["finetune"])
        # Reference lines: the other two methods with their chosen learning rates.
        for method, style in [("frozen", "--"), ("scratch", ":")]:
            rows = tuning[(tuning["method"] == method) & (tuning["images_per_class"] == budget) &
                          (tuning["head_lr"] == config.LEARNING_RATES[method]["head_lr"])]
            axis.axhline(rows["val_acc"].mean(), color=COLORS[method], linestyle=style,
                         linewidth=2, label=NAMES[method] + " (reference)")
        axis.set_xscale("log")
        axis.set_title(f"{budget} images per class", fontsize=10)
        axis.set_xlabel("Learning rate of the backbone (log scale)")
    axes[0].set_ylabel("Validation accuracy (%)")
    axes[1].legend(frameon=False, loc="lower left", fontsize=8)  # the empty corner
    figure.tight_layout()
    figure.savefig("results/lr_sweep.png")
    plt.close(figure)


def load_all_lengths(results):
    """Runs with 500 and 10,000 steps, plus the final runs, which had 2000 steps.

    Only the seeds that every training length has, so that the comparison is fair.
    """
    same_seeds = results[results["seed"].isin(config.LENGTH_SEEDS)]
    return pd.concat([pd.read_csv(config.LENGTH_FILE), same_seeds])


def plot_lengths(table):
    """Test accuracy against labels per class, one panel per training length."""
    summary = summarize(table, ["steps", "method", "images_per_class"], "test_acc")
    all_steps = sorted(table["steps"].unique())
    figure, axes = plt.subplots(1, len(all_steps), figsize=(9, 3.5), sharey=True)
    for axis, steps in zip(axes, all_steps):
        for method in config.METHODS:
            part = summary[(summary["steps"] == steps) & (summary["method"] == method)]
            axis.errorbar(part["images_per_class"], part["mean"], yerr=part["std"], capsize=3,
                          linewidth=2, markersize=6, marker=MARKERS[method],
                          color=COLORS[method], label=NAMES[method])
        axis.set_xscale("log")
        axis.set_xticks(config.LABEL_BUDGETS, [str(b) for b in config.LABEL_BUDGETS], fontsize=8)
        axis.minorticks_off()
        axis.set_title(f"{steps:,} training steps", fontsize=10)
        axis.set_xlabel("Images per class (log scale)")
    axes[0].set_ylabel("Test accuracy (%)")
    axes[0].legend(frameon=False, loc="lower right", fontsize=8)
    figure.tight_layout()
    figure.savefig("results/training_lengths.png")
    plt.close(figure)


def plot_examples():
    """One example image of every class."""
    images, labels, class_names = load_dataset()
    figure, axes = plt.subplots(2, 5, figsize=(7.5, 3.4))
    for number, axis in enumerate(axes.flat):
        first = (labels == number).nonzero()[0].item()
        axis.imshow(images[first].permute(1, 2, 0).numpy())
        axis.set_title(class_names[number], fontsize=8)
        axis.axis("off")
    figure.tight_layout()
    figure.savefig("results/examples.png")
    plt.close(figure)


def make_table(results, value):
    """Table: one row per method, one column per label budget, 'mean ± std' in the cells."""
    summary = summarize(results, ["method", "images_per_class"], value)
    lines = ["| Method | " + " | ".join(str(b) for b in config.LABEL_BUDGETS) + " |",
             "|---" * (len(config.LABEL_BUDGETS) + 1) + "|"]
    for method in config.METHODS:
        cells = []
        for budget in config.LABEL_BUDGETS:
            row = summary[(summary["method"] == method) & (summary["images_per_class"] == budget)]
            cells.append(f"{row['mean'].item():.1f} ± {row['std'].item():.1f}" if len(row) else "-")
        lines.append(f"| {NAMES[method]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def make_everything():
    plot_examples()
    if os.path.exists(config.LR_SWEEP_FILE) and os.path.exists(config.TUNING_FILE):
        plot_lr_sweep(pd.read_csv(config.LR_SWEEP_FILE), pd.read_csv(config.TUNING_FILE))
    if os.path.exists(config.RESULTS_FILE):
        results = pd.read_csv(config.RESULTS_FILE)
        plot_accuracy_vs_labels(results)
        with open("results/tables.md", "w") as file:
            file.write("Made by make_figures.py. Columns: labelled images per class.\n\n")
            file.write("## Test accuracy (%)\n\n" + make_table(results, "test_acc") + "\n\n")
            file.write("## Training accuracy (%)\n\n" + make_table(results, "train_acc") + "\n\n")
            if os.path.exists(config.LENGTH_FILE):
                lengths = load_all_lengths(results)
                plot_lengths(lengths)
                for steps in sorted(lengths["steps"].unique()):
                    part = lengths[lengths["steps"] == steps]
                    seeds = part["seed"].nunique()
                    file.write(f"## {steps} steps, {seeds} seeds: test accuracy (%)\n\n")
                    file.write(make_table(part, "test_acc") + "\n\n")
                    file.write(f"## {steps} steps, {seeds} seeds: training accuracy (%)\n\n")
                    file.write(make_table(part, "train_acc") + "\n\n")
        print(open("results/tables.md").read())


if __name__ == "__main__":
    make_everything()
