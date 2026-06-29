import argparse
import csv
import glob
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


FORCES = ["PeriodicTorsionForce", "LJForce", "CoulombForce"]


def load_energy_files(pattern):
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No energy files matched: {pattern}")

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
            raise ValueError(f"Energy key mismatch in {path}")
        energies.append(current_energy.float())
    return key_to_col, torch.cat(energies, dim=0)


def dataset_energy(pattern):
    key_to_col, energy = load_energy_files(pattern)
    columns = [key_to_col[force] for force in FORCES]
    values = energy[:, columns].sum(dim=1)
    return values[torch.isfinite(values)].cpu().numpy()


def generated_energy(summary_path):
    values = []
    with summary_path.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row.get("valid") != "True":
                continue
            energy = 0.0
            for force in FORCES:
                value = float(row[f"openmm_{force}"])
                if not math.isfinite(value):
                    break
                energy += value
            else:
                values.append(energy)
    if not values:
        raise ValueError(f"No valid finite generated energies in {summary_path}")
    return np.asarray(values, dtype=float)


def cumulative_topk_mean(values, top_k):
    sorted_values = np.sort(values)[:top_k]
    cumulative_mean = np.cumsum(sorted_values) / np.arange(1, len(sorted_values) + 1)
    return np.arange(1, len(sorted_values) + 1), cumulative_mean


def write_tsv(path, curves):
    path.parent.mkdir(parents=True, exist_ok=True)
    max_length = max(len(values) for _, values in curves)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("k\t" + "\t".join(label for label, _ in curves) + "\n")
        for index in range(max_length):
            row = [str(index + 1)]
            for _, values in curves:
                row.append(str(values[index]) if index < len(values) else "")
            handle.write("\t".join(row) + "\n")


def main(args):
    datasets = [
        (
            "PDB dataset",
            dataset_energy(args.pdb_energy_glob),
            "#d95f02",
            "--",
        ),
        (
            "Final filtered synthetic dataset",
            dataset_energy(args.filtered_energy_glob),
            "#1b9e77",
            "--",
        ),
        (
            "Best PDB-generated samples",
            generated_energy(Path(args.generated_pdb_root) / "summary.tsv"),
            "#e6863a",
            "-",
        ),
        (
            "Best synthetic-generated samples",
            generated_energy(Path(args.generated_synthetic_root) / "summary.tsv"),
            "#43b284",
            "-",
        ),
        (
            "PDB-generated samples, perturbed initialization",
            generated_energy(Path(args.perturbed_pdb_root) / "summary.tsv"),
            "#f0ad73",
            ":",
        ),
        (
            "Synthetic-generated samples, perturbed initialization",
            generated_energy(Path(args.perturbed_synthetic_root) / "summary.tsv"),
            "#7ccba2",
            ":",
        ),
    ]

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "axes.labelsize": 12,
            "legend.fontsize": 9,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, ax = plt.subplots(figsize=(9, 5.8), constrained_layout=True)
    curves = []
    for label, values, color, linestyle in datasets:
        x, cumulative_mean = cumulative_topk_mean(values, args.top_k)
        ax.plot(
            x,
            cumulative_mean,
            color=color,
            linestyle=linestyle,
            linewidth=2.2,
            label=f"{label} ($n={len(values):,}$)",
        )
        curves.append((label, cumulative_mean))

    ax.set_xlabel(r"Number of lowest-energy conformations, $k$")
    ax.set_ylabel(
        "Mean energy of the top-$k$ conformations "
        r"($\mathrm{kJ\,mol^{-1}}$)"
    )
    ax.set_xlim(1, args.top_k)
    ax.grid(alpha=0.25)
    ax.legend(frameon=True)

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    write_tsv(Path(args.output_tsv), curves)
    print(f"Saved {output_path}")
    print(f"Saved {args.output_tsv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--top_k", type=int, default=100)
    parser.add_argument(
        "--pdb_energy_glob",
        default="dataset/full_peptides/energy/peptides_len9_shard*.pt",
    )
    parser.add_argument(
        "--filtered_energy_glob",
        default=(
            "dataset/synth/high_energy_5_lj1000_iqr/full_peptides/energy/"
            "peptides_len9_synth_200k.pt"
        ),
    )
    parser.add_argument(
        "--generated_pdb_root",
        default=(
            "pdbs/low_energy/full_peptide_cv_best_sampling/"
            "pdb/lr0.001_steps200"
        ),
    )
    parser.add_argument(
        "--generated_synthetic_root",
        default=(
            "pdbs/low_energy/full_peptide_cv_best_sampling/"
            "synth_lj1000_iqr/lr0.001_steps200"
        ),
    )
    parser.add_argument(
        "--perturbed_pdb_root",
        default=(
            "pdbs/low_energy/perturbed_initialization/pdb/"
            "noise10_lr0.001_steps200_job24040669"
        ),
    )
    parser.add_argument(
        "--perturbed_synthetic_root",
        default=(
            "pdbs/low_energy/perturbed_initialization/synth_lj1000_iqr/"
            "noise10_lr0.001_steps200_job24040669"
        ),
    )
    parser.add_argument(
        "--output_path",
        default="figures/Peptide_Top100_CumulativeMeanEnergy_BestGenerated.pdf",
    )
    parser.add_argument(
        "--output_tsv",
        default="figures/Peptide_Top100_CumulativeMeanEnergy_BestGenerated.tsv",
    )
    main(parser.parse_args())
