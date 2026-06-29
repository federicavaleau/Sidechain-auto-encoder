import argparse
import glob
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


ENERGY_TERMS = [
    ("LJForce", "Lennard--Jones energy"),
    ("CoulombForce", "Coulomb energy"),
    ("PeriodicTorsionForce", "Periodic torsion energy"),
]


def load_energy(pattern):
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No energy files matched {pattern}")

    key_to_col = None
    energies = []
    for path in paths:
        current_keys, current_energy = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )
        if key_to_col is None:
            key_to_col = current_keys
        elif current_keys != key_to_col:
            raise ValueError(f"Energy column mismatch in {path}")
        energies.append(current_energy.float())
    return key_to_col, torch.cat(energies, dim=0)


def extract_values(key_to_col, energy, term):
    if term == "sum":
        columns = [key_to_col[name] for name, _ in ENERGY_TERMS]
        values = energy[:, columns].sum(dim=1)
    else:
        values = energy[:, key_to_col[term]]
    values = values[torch.isfinite(values)]
    return values.cpu().numpy()


def plot_four_panels(datasets, title, output_path):
    panels = ENERGY_TERMS + [("sum", "Sum of the three energy terms")]
    fallback_colors = ["#d95f02", "#1b9e77", "#7570b3", "#e7298a"]

    def dataset_color(label, index):
        normalized = label.lower()
        if "pdb" in normalized or "backbone" in normalized:
            return "#d95f02"
        if "synthetic" in normalized or "synth" in normalized:
            return "#1b9e77"
        return fallback_colors[index % len(fallback_colors)]

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "legend.fontsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))

    for ax, (term, panel_title) in zip(axes.flat, panels):
        panel_values = [
            extract_values(key_to_col, energy, term)
            for _, key_to_col, energy in datasets
        ]
        combined = np.concatenate(panel_values)
        lower, upper = np.quantile(combined, [0.005, 0.995])
        if lower == upper:
            lower, upper = combined.min(), combined.max()
        bins = np.linspace(lower, upper, 101)

        for index, ((label, _, _), values) in enumerate(zip(datasets, panel_values)):
            color = dataset_color(label, index)
            visible = values[(values >= lower) & (values <= upper)]
            ax.hist(
                visible,
                bins=bins,
                density=True,
                histtype="stepfilled",
                alpha=0.42,
                color=color,
                label=f"{label} ($n={len(values):,}$)",
            )
            ax.hist(
                visible,
                bins=bins,
                density=True,
                histtype="step",
                linewidth=1.2,
                color=color,
            )

        ax.set_title(panel_title, fontweight="bold")
        ax.set_xlabel(r"Energy ($\mathrm{kJ\,mol^{-1}}$)")
        ax.set_ylabel("Density")
        ax.grid(alpha=0.18)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.suptitle(title, fontsize=15, fontweight="bold", y=0.985)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=len(datasets),
        frameon=True,
    )
    fig.subplots_adjust(top=0.84, bottom=0.08, hspace=0.34, wspace=0.20)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    print(f"Saved {output_path}")
    print(f"Saved {output_path.with_suffix('.png')}")


def main(args):
    datasets = []
    for label, pattern in zip(args.labels, args.energy_patterns):
        key_to_col, energy = load_energy(pattern)
        missing = [term for term, _ in ENERGY_TERMS if term not in key_to_col]
        if missing:
            raise KeyError(f"{label} is missing energy terms: {missing}")
        datasets.append((label, key_to_col, energy))
    plot_four_panels(datasets, args.title, args.output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Plot four-panel peptide energy distributions for LJ, Coulomb, "
            "periodic torsion, and their sum."
        )
    )
    parser.add_argument("--energy_patterns", nargs="+", required=True)
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--output_path", required=True)
    parsed = parser.parse_args()
    if len(parsed.energy_patterns) != len(parsed.labels):
        parser.error("--energy_patterns and --labels must have equal length")
    main(parsed)
