import argparse
from pathlib import Path

import torch

from amino.visualize.energy_dist import plot_energy_dist


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot the energy distribution of the 9-mer peptide backbone dataset."
    )
    parser.add_argument(
        "--energy_path",
        default="dataset/backbone_tensors/energy/peptides.pt",
        help="Path to the saved peptide energy tensor.",
    )
    parser.add_argument(
        "--output_path",
        default="figures/Combined_energy_dist_peptides_len9.pdf",
        help="Where to save the resulting PDF.",
    )
    parser.add_argument(
        "--label",
        default="9-mer peptide backbone dataset",
        help="Legend label for the plotted dataset.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    key_to_col, energy = torch.load(args.energy_path, weights_only=True)

    fig = plot_energy_dist(
        key_to_col,
        [energy],
        [args.label],
        iqr=False,
        plot_sum=True,
        kde=False,
    )
    fig.suptitle("9-mer Peptide Backbone Energy Distributions", fontsize=14)

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    print(f"Saved figure to {output_path}")
