import argparse
import math
from pathlib import Path

import torch

AA_ORDER = [
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
]
AA_TO_ID = {aa: idx for idx, aa in enumerate(AA_ORDER)}
NUM_TORSIONS = 6


def encode_angle(angle):
    return torch.tensor(
        [math.sin(angle), math.cos(angle), math.sin(3 * angle), math.cos(3 * angle)],
        dtype=torch.float32,
    )


def build_dataset(phi, psi):
    peptide_length = 9
    residue_type_ids = torch.full(
        (1, peptide_length),
        AA_TO_ID["GLY"],
        dtype=torch.long,
    )
    position_ids = torch.arange(peptide_length, dtype=torch.long).unsqueeze(0)
    torsion_mask = torch.zeros((1, peptide_length, NUM_TORSIONS), dtype=torch.bool)

    # phi is undefined for the first residue; psi is undefined for the last.
    torsion_mask[:, 1:, 0] = True
    torsion_mask[:, :-1, 1] = True

    torsion_features = torch.zeros((1, peptide_length, NUM_TORSIONS * 4), dtype=torch.float32)
    torsion_features[:, 1:, 0:4] = encode_angle(phi)
    torsion_features[:, :-1, 4:8] = encode_angle(psi)

    return {
        "residue_type_ids": residue_type_ids,
        "position_ids": position_ids,
        "torsion_features": torsion_features,
        "torsion_mask": torsion_mask,
        "aa_to_id": AA_TO_ID,
        "description": "Single straight/extended GLY9 peptide token dataset for sampling initialization.",
        "phi": phi,
        "psi": psi,
    }


def main(args):
    data = build_dataset(phi=args.phi, psi=args.psi)
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, output_path)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Create a one-sample straight GLY9 processed peptide dataset."
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="dataset/straight/full_peptides/processed/straight_gly9.pt",
    )
    parser.add_argument("--phi", type=float, default=-math.pi)
    parser.add_argument("--psi", type=float, default=math.pi)
    main(parser.parse_args())
