import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_COMPONENTS = ["LJForce", "CoulombForce", "PeriodicTorsionForce"]


def parse_energy(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return math.inf
    return value if math.isfinite(value) else math.inf


def load_valid_rows(summary_path, components):
    rows = []
    with open(summary_path, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            if row.get("valid", "False") != "True":
                continue

            predicted = sum(parse_energy(row[f"pred_{term}"]) for term in components)
            openmm = sum(parse_energy(row[f"openmm_{term}"]) for term in components)
            if not (math.isfinite(predicted) and math.isfinite(openmm)):
                continue

            rows.append(
                {
                    "sample_idx": int(row["sample_idx"]),
                    "predicted": predicted,
                    "openmm": openmm,
                }
            )
    if not rows:
        raise ValueError(f"No valid finite generated samples found in {summary_path}")
    return rows


def recall_curve(rows, true_top_k, max_pred_rank):
    if len(rows) < true_top_k:
        raise ValueError(
            f"Need at least {true_top_k} valid samples, found {len(rows)}"
        )

    true_top = {
        row["sample_idx"]
        for row in sorted(rows, key=lambda row: row["openmm"])[:true_top_k]
    }
    predicted_order = sorted(rows, key=lambda row: row["predicted"])

    x_values = []
    recall_values = []
    recovered = set()
    max_rank = min(max_pred_rank, len(predicted_order))
    for rank in range(1, max_rank + 1):
        sample_idx = predicted_order[rank - 1]["sample_idx"]
        if sample_idx in true_top:
            recovered.add(sample_idx)
        x_values.append(rank)
        recall_values.append(100.0 * len(recovered) / true_top_k)

    return np.array(x_values), np.array(recall_values)


def write_curves_tsv(path, curves):
    max_len = max(
        len(y)
        for labels in curves.values()
        for _, y in labels.values()
    )
    with open(path, "w", encoding="utf-8") as handle:
        header = ["predicted_rank"]
        for top_k, labels in curves.items():
            for label in labels:
                header.append(f"top{top_k}_{label}")
        handle.write("\t".join(header) + "\n")

        for idx in range(max_len):
            row = [str(idx + 1)]
            for _, labels in curves.items():
                for _, y in labels.values():
                    row.append(str(y[idx]) if idx < len(y) else "")
            handle.write("\t".join(row) + "\n")


def main(args):
    components = [term.strip() for term in args.components.split(",") if term.strip()]
    datasets = {
        "generated pdb": load_valid_rows(Path(args.generated_pdb_root) / "summary.tsv", components),
        "generated synthetic": load_valid_rows(
            Path(args.generated_synth_root) / "summary.tsv", components
        ),
    }

    top_ks = [int(value) for value in args.true_top_ks.split(",")]
    colors = {
        "generated pdb": "#d95f02",
        "generated synthetic": "#1b9e77",
    }

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "axes.labelsize": 12,
            "axes.titlesize": 13,
            "legend.fontsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(1, len(top_ks), figsize=(6 * len(top_ks), 4.8), constrained_layout=True)
    if len(top_ks) == 1:
        axes = [axes]

    curves_for_tsv = {}
    for ax, top_k in zip(axes, top_ks):
        curves_for_tsv[top_k] = {}
        for label, rows in datasets.items():
            x, y = recall_curve(
                rows=rows,
                true_top_k=top_k,
                max_pred_rank=args.max_pred_rank,
            )
            ax.plot(x, y, linewidth=2.4, color=colors[label], label=label)
            curves_for_tsv[top_k][label] = (x, y)

        ax.set_title(f"Recall of OpenMM Top {top_k}", fontweight="bold")
        ax.set_xlabel(f"Top predicted samples, 1 to {args.max_pred_rank}")
        ax.set_ylabel("Recall (%)")
        ax.set_ylim(-3, 103)
        ax.set_xlim(1, args.max_pred_rank)
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=True)

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)

    if args.output_tsv:
        write_curves_tsv(Path(args.output_tsv), curves_for_tsv)

    print(f"Wrote {output_path}")
    if args.output_tsv:
        print(f"Wrote {args.output_tsv}")
    for label, rows in datasets.items():
        print(f"{label}: {len(rows)} valid finite samples")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Plot recall of OpenMM top-K generated samples as more predicted-low-energy "
            "samples are considered."
        )
    )
    parser.add_argument(
        "--generated_pdb_root",
        type=str,
        default="pdbs/low_energy/full_peptides_len9_smalltest",
    )
    parser.add_argument(
        "--generated_synth_root",
        type=str,
        default="pdbs/low_energy/full_peptides_len9_high_energy_lj1000_iqr_lr0.01_2000",
    )
    parser.add_argument("--true_top_ks", type=str, default="10,50")
    parser.add_argument("--max_pred_rank", type=int, default=500)
    parser.add_argument(
        "--components",
        type=str,
        default=",".join(DEFAULT_COMPONENTS),
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="figures/GeneratedPeptides_RecallTop10Top50.pdf",
    )
    parser.add_argument(
        "--output_tsv",
        type=str,
        default="figures/GeneratedPeptides_RecallTop10Top50.tsv",
    )
    main(parser.parse_args())
