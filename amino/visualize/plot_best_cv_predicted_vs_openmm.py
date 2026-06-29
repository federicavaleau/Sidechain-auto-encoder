import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


TERMS = ["LJForce", "CoulombForce", "PeriodicTorsionForce"]
TERM_LABELS = {
    "LJForce": "Lennard-Jones",
    "CoulombForce": "Coulomb",
    "PeriodicTorsionForce": "Periodic torsion",
}
DATASET_LABELS = {
    "pdb": "PDB-trained model",
    "synth_lj1000_iqr": "Synthetic-trained model",
}


def finite_float(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def load_valid_energies(summary_path):
    values = {term: {"predicted": [], "openmm": []} for term in TERMS}
    sample_indices = []
    with summary_path.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row.get("valid") != "True":
                continue
            parsed = {}
            for term in TERMS:
                predicted = finite_float(row.get(f"pred_{term}"))
                openmm = finite_float(row.get(f"openmm_{term}"))
                if predicted is None or openmm is None:
                    break
                parsed[term] = (predicted, openmm)
            else:
                sample_indices.append(int(row["sample_idx"]))
                for term, (predicted, openmm) in parsed.items():
                    values[term]["predicted"].append(predicted)
                    values[term]["openmm"].append(openmm)

    for term in TERMS:
        for key in ["predicted", "openmm"]:
            values[term][key] = np.asarray(values[term][key], dtype=float)
    return values, np.asarray(sample_indices, dtype=int)


def shared_limits(arrays, full_range=False):
    combined = np.concatenate(arrays)
    if full_range:
        lower, upper = combined.min(), combined.max()
    else:
        lower, upper = np.quantile(combined, [0.005, 0.995])
    margin = 0.04 * max(upper - lower, 1.0)
    return lower - margin, upper + margin


def add_identity_line(ax, limits):
    ax.plot(limits, limits, linestyle="--", color="0.2", linewidth=1.2, zorder=1)
    ax.set_xlim(limits)
    ax.set_ylim(limits)
    ax.set_aspect("equal", adjustable="box")


def plot_combined_best(root, output_path, full_range=False):
    colors = {"pdb": "#d95f02", "synth_lj1000_iqr": "#1b9e77"}
    datasets = {}
    totals = {}
    for dataset in DATASET_LABELS:
        summary = root / dataset / "lr0.001_steps200" / "summary.tsv"
        values, _ = load_valid_energies(summary)
        datasets[dataset] = values
        totals[dataset] = {
            "predicted": sum(values[term]["predicted"] for term in TERMS),
            "openmm": sum(values[term]["openmm"] for term in TERMS),
        }

    limits = shared_limits(
        [
            totals[dataset][axis]
            for dataset in DATASET_LABELS
            for axis in ["predicted", "openmm"]
        ],
        full_range=full_range,
    )
    fig, ax = plt.subplots(figsize=(7.2, 6.2), constrained_layout=True)
    for dataset, label in DATASET_LABELS.items():
        predicted = totals[dataset]["predicted"]
        openmm = totals[dataset]["openmm"]
        mae = np.mean(np.abs(predicted - openmm))
        correlation = np.corrcoef(predicted, openmm)[0, 1]
        ax.scatter(
            predicted,
            openmm,
            s=14,
            alpha=0.38,
            color=colors[dataset],
            edgecolors="none",
            label=f"{label}: $n={len(predicted):,}$, MAE={mae:.1f}, $r={correlation:.2f}$",
        )
    add_identity_line(ax, limits)
    ax.set_xlabel(r"Predicted summed energy ($\mathrm{kJ\,mol^{-1}}$)")
    ax.set_ylabel(r"OpenMM summed energy ($\mathrm{kJ\,mol^{-1}}$)")
    title = "Predicted vs OpenMM Energy for Best CV Sampling Runs"
    if not full_range:
        title += "\nAxes show the pooled 0.5th--99.5th percentile range"
    ax.set_title(title, fontweight="bold")
    ax.grid(alpha=0.2)
    ax.legend(frameon=True, fontsize=9)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".png"), dpi=300, bbox_inches="tight")


def plot_component_lr_grid(root, output_path, full_range=False):
    learning_rates = ["0.001", "0.01", "0.1"]
    colors = {"0.001": "#2d6395", "0.01": "#d96b27", "0.1": "#2a9d6f"}
    datasets = list(DATASET_LABELS)
    loaded = {}
    for dataset in datasets:
        for lr in learning_rates:
            summary = root / dataset / f"lr{lr}_steps200" / "summary.tsv"
            loaded[(dataset, lr)], _ = load_valid_energies(summary)

    fig, axes = plt.subplots(3, 2, figsize=(12, 15))
    for row, term in enumerate(TERMS):
        for column, dataset in enumerate(datasets):
            ax = axes[row, column]
            arrays = []
            for lr in learning_rates:
                values = loaded[(dataset, lr)][term]
                arrays.extend([values["predicted"], values["openmm"]])
            limits = shared_limits(arrays, full_range=full_range)

            for lr in learning_rates:
                values = loaded[(dataset, lr)][term]
                predicted = values["predicted"]
                openmm = values["openmm"]
                mae = np.mean(np.abs(predicted - openmm))
                ax.scatter(
                    predicted,
                    openmm,
                    s=12,
                    alpha=0.35,
                    color=colors[lr],
                    edgecolors="none",
                    label=f"LR={lr}: $n={len(predicted):,}$, MAE={mae:.1f}",
                )
            add_identity_line(ax, limits)
            ax.set_title(
                f"{DATASET_LABELS[dataset]}: {TERM_LABELS[term]}",
                fontweight="bold",
            )
            ax.set_xlabel(r"Predicted energy ($\mathrm{kJ\,mol^{-1}}$)")
            ax.set_ylabel(r"OpenMM energy ($\mathrm{kJ\,mol^{-1}}$)")
            ax.grid(alpha=0.2)
            ax.legend(frameon=True, fontsize=8)

    if not full_range:
        fig.text(
            0.5,
            0.005,
            "Axes in each panel show the pooled 0.5th--99.5th percentile range.",
            ha="center",
            fontsize=9,
        )
    fig.subplots_adjust(top=0.98, bottom=0.04, hspace=0.25, wspace=0.20)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".png"), dpi=300, bbox_inches="tight")


def main(args):
    root = Path(args.sample_root)
    plot_combined_best(root, Path(args.combined_output), full_range=args.full_range)
    plot_component_lr_grid(
        root,
        Path(args.grid_output),
        full_range=args.full_range,
    )
    print(f"Saved {args.combined_output}")
    print(f"Saved {args.grid_output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sample_root",
        default="pdbs/low_energy/full_peptide_cv_best_sampling",
    )
    parser.add_argument(
        "--combined_output",
        default="figures/BestCVModels_Predicted_vs_OpenMM_Energy.pdf",
    )
    parser.add_argument(
        "--grid_output",
        default="figures/BestCVModels_EnergyTerms_LearningRates_Grid.pdf",
    )
    parser.add_argument(
        "--full_range",
        action="store_true",
        help="Display the full finite energy range instead of percentile limits.",
    )
    main(parser.parse_args())
