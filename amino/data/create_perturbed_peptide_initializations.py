import argparse
import math
from pathlib import Path

import torch


def feature_to_angles(torsion_features, torsion_mask):
    angles = torch.zeros(
        *torsion_features.shape[:2],
        torsion_mask.shape[2],
        dtype=torsion_features.dtype,
    )
    for torsion_idx in range(torsion_mask.shape[2]):
        start = torsion_idx * 4
        angles[:, :, torsion_idx] = torch.atan2(
            torsion_features[:, :, start],
            torsion_features[:, :, start + 1],
        )
    return angles * torsion_mask.float()


def angles_to_features(angles, torsion_mask):
    features = torch.zeros(
        *angles.shape[:2],
        angles.shape[2] * 4,
        dtype=angles.dtype,
    )
    valid = torsion_mask.float()
    for torsion_idx in range(angles.shape[2]):
        theta = angles[:, :, torsion_idx]
        start = torsion_idx * 4
        features[:, :, start] = torch.sin(theta) * valid[:, :, torsion_idx]
        features[:, :, start + 1] = torch.cos(theta) * valid[:, :, torsion_idx]
        features[:, :, start + 2] = torch.sin(3 * theta) * valid[:, :, torsion_idx]
        features[:, :, start + 3] = torch.cos(3 * theta) * valid[:, :, torsion_idx]
    return features


def main(args):
    generator = torch.Generator().manual_seed(args.seed)
    source = torch.load(args.input_path, map_location="cpu", weights_only=True)
    required = {
        "residue_type_ids",
        "position_ids",
        "torsion_features",
        "torsion_mask",
    }
    missing = required.difference(source)
    if missing:
        raise KeyError(f"Input dataset is missing fields: {sorted(missing)}")

    dataset_size = source["residue_type_ids"].shape[0]
    source_indices = torch.randint(
        dataset_size,
        (args.num_samples,),
        generator=generator,
    )
    residue_type_ids = source["residue_type_ids"][source_indices].clone()
    position_ids = source["position_ids"][source_indices].clone()
    torsion_mask = source["torsion_mask"][source_indices].clone()
    torsion_features = source["torsion_features"][source_indices].clone()

    angles = feature_to_angles(torsion_features, torsion_mask)
    noise_std = math.radians(args.noise_deg)
    noise = torch.randn(
        angles.shape,
        generator=generator,
        dtype=angles.dtype,
    ) * noise_std
    perturbed_angles = angles + noise * torsion_mask.float()
    perturbed_angles = ((perturbed_angles + math.pi) % (2 * math.pi)) - math.pi
    perturbed_angles *= torsion_mask.float()

    output = {
        "residue_type_ids": residue_type_ids,
        "position_ids": position_ids,
        "torsion_features": angles_to_features(perturbed_angles, torsion_mask),
        "torsion_mask": torsion_mask,
        "aa_to_id": source.get("aa_to_id"),
        "source_indices": source_indices,
        "initialization": "Gaussian perturbation of dataset torsion angles",
        "noise_deg": args.noise_deg,
        "seed": args.seed,
    }

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, output_path)
    print(f"Wrote {args.num_samples} perturbed initializations to {output_path}")
    print(f"Angular noise standard deviation: {args.noise_deg} degrees")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Create peptide sampling initializations by adding wrapped Gaussian "
            "noise to conformations selected from a processed peptide dataset."
        )
    )
    parser.add_argument(
        "--input_path",
        default="dataset/full_peptides/processed/peptides_len9_tokens.pt",
    )
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--num_samples", type=int, default=2000)
    parser.add_argument("--noise_deg", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    main(parser.parse_args())
