import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_CUTOFFS = [5, 50, 70, 90]
DEFAULT_TOP_KS = [10, 100, 500, 5000]
DEFAULT_AMINO_ACIDS = ["ARG", "LYS", "MET"]
MODEL_ORDER = ["torsion", "mapping"]
LR_ORDER = ["1", "10"]
MODEL_LABELS = {
    "torsion": "Torsion",
    "mapping": "Hybrid",
}
MODEL_COLORS = {
    "torsion": "#2f6f9f",
    "mapping": "#c65f2e",
}
LR_HATCHES = {
    "1": "",
    "10": "////",
}


def parse_int_list(value):
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def load_rmsd_rows(results_root, cutoffs, top_ks):
    rows = {}
    missing_files = []

    for cutoff in cutoffs:
        for top_k in top_ks:
            summary_path = (
                results_root
                / f"high_energy_{cutoff}"
                / "realism"
                / f"nearest_neighbor_rmsd_summary_top_{top_k}_pdb.csv"
            )
            if not summary_path.exists():
                missing_files.append(summary_path)
                continue

            with summary_path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    key = (
                        cutoff,
                        top_k,
                        row["amino_acid"],
                        row["model"],
                        row["lr"],
                    )
                    rows[key] = {
                        "mean": float(row["mean_rmsd"]),
                        "min": float(row["min_rmsd"]),
                        "max": float(row["max_rmsd"]),
                    }

    if missing_files:
        missing = "\n".join(str(path) for path in missing_files)
        raise FileNotFoundError(f"Missing RMSD summary files:\n{missing}")

    return rows


def plot_grid(rows, output_path, cutoffs, top_ks, amino_acids):
    plt.rcParams.update(
        {
            "font.family": "serif",
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "legend.fontsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "hatch.linewidth": 0.8,
        }
    )

    fig, axes = plt.subplots(
        len(cutoffs),
        len(amino_acids),
        figsize=(4.6 * len(amino_acids), 3.2 * len(cutoffs)),
        sharey=True,
        constrained_layout=True,
    )

    x = np.arange(len(top_ks))
    width = 0.18
    offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * width
    bar_specs = [
        (model, lr)
        for model in MODEL_ORDER
        for lr in LR_ORDER
    ]

    for row_idx, cutoff in enumerate(cutoffs):
        for col_idx, amino_acid in enumerate(amino_acids):
            ax = axes[row_idx][col_idx]

            for bar_idx, (model, lr) in enumerate(bar_specs):
                means = []
                lower = []
                upper = []
                for top_k in top_ks:
                    value = rows.get((cutoff, top_k, amino_acid, model, lr))
                    if value is None:
                        means.append(np.nan)
                        lower.append(0.0)
                        upper.append(0.0)
                        continue
                    means.append(value["mean"])
                    lower.append(value["mean"] - value["min"])
                    upper.append(value["max"] - value["mean"])

                label = f"{MODEL_LABELS[model]}, LR {lr}"
                ax.bar(
                    x + offsets[bar_idx],
                    means,
                    width,
                    label=label,
                    color=MODEL_COLORS[model],
                    hatch=LR_HATCHES[lr],
                    edgecolor="black",
                    linewidth=0.45,
                    yerr=np.vstack([lower, upper]),
                    error_kw={
                        "elinewidth": 0.9,
                        "ecolor": "0.2",
                        "capsize": 2.5,
                        "capthick": 0.9,
                    },
                )

            if row_idx == 0:
                ax.set_title(amino_acid)
            if col_idx == 0:
                ax.set_ylabel(f"Cutoff {cutoff}\nRMSD")
            ax.set_xticks(x)
            ax.set_xticklabels([f"Top {top_k}" for top_k in top_ks], rotation=35, ha="right")
            ax.grid(axis="y", alpha=0.25)
            ax.set_axisbelow(True)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=True,
        bbox_to_anchor=(0.5, 1.02),
    )
    fig.suptitle("Nearest-neighbor RMSD by amino acid and energy cutoff", y=1.055)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main(args):
    results_root = Path(args.results_root)
    cutoffs = parse_int_list(args.cutoffs)
    top_ks = parse_int_list(args.top_ks)
    amino_acids = [item.strip() for item in args.amino_acids.split(",") if item.strip()]

    rows = load_rmsd_rows(results_root, cutoffs, top_ks)
    output_path = Path(args.output_path)
    plot_grid(rows, output_path, cutoffs, top_ks, amino_acids)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Plot nearest-neighbor RMSD grouped bars by amino acid and energy cutoff."
    )
    parser.add_argument(
        "--results_root",
        type=str,
        default="results/synth",
        help="Root containing high_energy_<cutoff>/realism RMSD summary CSVs.",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="results/synth/realism_rmsd_grid.png",
    )
    parser.add_argument("--cutoffs", type=str, default=",".join(map(str, DEFAULT_CUTOFFS)))
    parser.add_argument("--top_ks", type=str, default=",".join(map(str, DEFAULT_TOP_KS)))
    parser.add_argument(
        "--amino_acids",
        type=str,
        default=",".join(DEFAULT_AMINO_ACIDS),
    )
    main(parser.parse_args())
