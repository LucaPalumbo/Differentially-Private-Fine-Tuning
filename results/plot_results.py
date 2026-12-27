"""Generate the GLUE result figures from the recorded three-seed runs."""

import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator

RESULTS = Path(__file__).resolve().parent
DATASETS = {"sst2": "SST-2", "qnli": "QNLI", "qqp": "QQP", "mnli": "MNLI matched"}
METHODS = {
    "head_only": ("Head only", "#526277", "s"),
    "soft_prompt": ("Soft prompt", "#047B83", "^"),
    "prefix": ("Prefix", "#187447", "v"),
    "ia3": ("(IA)³", "#9E4A10", "D"),
    "lora": ("LoRA", "#2C52B5", "o"),
    "soft_prompt_lora": ("Soft prompt + LoRA", "#8B4092", "P"),
    "prefix_lora": ("Prefix + LoRA", "#693BBA", "X"),
    "full": ("Full fine-tuning", "#AF3046", "h"),
}
PROFILES = {
    "non_private": ("Without DP", "#316BB6", "o", 0.13),
    "dp_eps8": ("With DP (ε = 8)", "#AD3B26", "D", -0.13),
}
SEEDS = (42, 404, 1337)


def load_scores():
    records = json.loads((RESULTS / "results_metrics.json").read_text())
    groups = {}
    for run in records.values():
        config = run["config"]
        dataset, method, profile, seed = (
            config[key] for key in ("dataset", "method", "profile", "seed")
        )
        split = "validation_matched" if dataset == "mnli" else "validation"
        group = groups.setdefault((dataset, method, profile), {})
        if seed in group:
            raise ValueError(f"Duplicate run for {(dataset, method, profile, seed)}")
        group[seed] = (
            100 * run["scores"][split]["accuracy"],
            run["trainable_parameter_count"],
        )
    estimates = {}
    for key, group in groups.items():
        scores, counts = zip(*(group[seed] for seed in SEEDS))
        if set(group) != set(SEEDS) or len(set(counts)) != 1:
            raise ValueError(f"Inconsistent runs for {key}")
        estimates[key] = (mean(scores), stdev(scores), counts[0])
    return estimates


def accuracy_by_privacy(estimates, output):
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.0), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.185, right=0.966, top=0.85, bottom=0.125, wspace=0.13, hspace=0.30)
    fig.suptitle("Validation accuracy with and without DP", x=0.185, ha="left", fontsize=20, fontweight="bold")
    handles = [
        Line2D([], [], marker=marker, linestyle="none", markersize=6,
               markerfacecolor="white" if profile == "non_private" else color,
               markeredgecolor=color, label=label)
        for profile, (label, color, marker, _) in PROFILES.items()
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.176, 0.943), ncol=2, frameon=False)

    for ax, (dataset, title) in zip(axes.flat, DATASETS.items()):
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_yticks(range(len(METHODS)), [m[0] for m in METHODS.values()])
        ax.set_ylim(len(METHODS) - 0.55, -0.48)
        ax.set_xlim(40, 90)
        ax.xaxis.set_major_locator(MultipleLocator(10))
        ax.grid(axis="x")
        ax.tick_params(axis="both", length=0)
        for row, method in enumerate(METHODS):
            means = [estimates[dataset, method, profile][0] for profile in PROFILES]
            offsets = [offset for _, _, _, offset in PROFILES.values()]
            ax.plot(means, [row + offset for offset in offsets], color="#ACB7C7", lw=1.15, zorder=2)
            for profile, (_, color, marker, offset) in PROFILES.items():
                avg, sd, _ = estimates[dataset, method, profile]
                ax.errorbar(
                    avg, row + offset, xerr=sd, color=color, fmt=marker, markersize=4.5,
                    markerfacecolor="white" if profile == "non_private" else color,
                    capsize=2, elinewidth=1.05, zorder=3,
                )
        if dataset == "sst2":
            full_row = list(METHODS).index("full")
            before, after = [estimates[dataset, "full", profile][0] for profile in PROFILES]
            ax.text((before + after) / 2, full_row - 0.11, f"−{before - after:.2f} pp",
                    ha="center", va="bottom", color="#AD3B26", fontsize=9,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    fig.supxlabel("Validation accuracy (%)", x=0.575, y=0.064, color="#263344")
    fig.text(0.185, 0.026, "Points show the mean across 3 seeds. Whiskers show ±1 sample SD.",
             color="#526277", fontsize=9)
    fig.savefig(output, dpi=190)
    plt.close(fig)


def private_accuracy_by_parameters(estimates, output):
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.1), sharex=True)
    fig.subplots_adjust(left=0.10, right=0.965, top=0.785, bottom=0.145, wspace=0.21, hspace=0.32)
    fig.suptitle("Private accuracy vs. trainable parameters", x=0.10, ha="left", fontsize=20, fontweight="bold")
    fig.text(0.10, 0.925, "BERT-tiny on GLUE at ε = 8 · means across 3 seeds", color="#526277", fontsize=11)
    handles = [
        Line2D([], [], marker=marker, linestyle="none", markersize=7, color=color, label=label)
        for label, color, marker in METHODS.values()
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.092, 0.909), ncol=4, frameon=False)

    for ax, (dataset, title) in zip(axes.flat, DATASETS.items()):
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xscale("log")
        ax.set_xlim(190, 6_000_000)
        ax.xaxis.set_major_locator(FixedLocator([250, 1_000, 10_000, 100_000, 1_000_000, 5_000_000]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}" if x < 1_000 else
                                                   f"{x/1e3:g}k" if x < 1e6 else f"{x/1e6:g}M"))
        ax.grid(axis="both")
        ax.tick_params(axis="both", which="both", length=0)
        ax.margins(y=0.17)
        for method, (_, color, marker) in METHODS.items():
            avg, sd, count = estimates[dataset, method, "dp_eps8"]
            ax.errorbar(count, avg, yerr=sd, fmt=marker, color=color, markersize=6.5,
                        capsize=2.5, elinewidth=1.15, zorder=3)
    fig.supxlabel("Trainable parameters (log scale)", x=0.533, y=0.07, color="#263344")
    fig.supylabel("Validation accuracy (%)", x=0.025, color="#263344")
    fig.text(0.10, 0.028, "Whiskers show ±1 sample SD. Each dataset has its own accuracy scale.",
             color="#526277", fontsize=9)
    fig.savefig(output, dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": "#172534",
        "axes.labelcolor": "#263344",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#C7D0DC",
        "grid.color": "#DFE5ED",
        "grid.linewidth": 0.7,
        "xtick.color": "#435268",
        "ytick.color": "#435268",
    })
    scores = load_scores()
    figure_dir = RESULTS / "figures"
    figure_dir.mkdir(exist_ok=True)
    accuracy_by_privacy(scores, figure_dir / "accuracy_by_privacy.png")
    private_accuracy_by_parameters(scores, figure_dir / "private_accuracy_by_parameters.png")
