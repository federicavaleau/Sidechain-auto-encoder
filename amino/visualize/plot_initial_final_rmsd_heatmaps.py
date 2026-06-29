import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from amino.data.preprocess_full_peptides import AA_TO_ID
from amino.models.PeptideCoordinateDecoder import PeptideCoordinateDecoderLightning
from amino.utils.utils import extract_residue_type_atom_order


DATASETS = {
    "pdb": "PDB",
    "synth_lj1000_iqr": "Synthetic",
}
DECODER_CHECKPOINTS = {
    "pdb": (
        "checkpoints/full_peptides/decoder/20260617143923893094/"
        "best_epoch=284-val_rmsd=0.1298.ckpt"
    ),
    "synth_lj1000_iqr": (
        "checkpoints/full_peptides/decoder/20260617143539541804/"
        "best_epoch=293-val_rmsd=0.1405.ckpt"
    ),
}
LEARNING_RATES = ["0.001", "0.01", "0.1"]
STEPS = [200, 400, 800]


def read_pdb_atoms(path):
    atoms = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            key = (
                line[21:22],
                line[22:26].strip(),
                line[26:27],
                line[12:16].strip(),
            )
            atoms[key] = np.array(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                dtype=float,
            )
    return atoms


def kabsch_rmsd(initial_path, final_path):
    initial = read_pdb_atoms(initial_path)
    final = read_pdb_atoms(final_path)
    keys = sorted(initial.keys() & final.keys())
    if len(keys) < 3:
        raise ValueError(
            f"Fewer than three matching atoms in {initial_path} and {final_path}"
        )

    mobile = np.stack([initial[key] for key in keys])
    target = np.stack([final[key] for key in keys])
    mobile_centered = mobile - mobile.mean(axis=0, keepdims=True)
    target_centered = target - target.mean(axis=0, keepdims=True)

    covariance = mobile_centered.T @ target_centered
    u, _, vt = np.linalg.svd(covariance)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1, :] *= -1
        rotation = vt.T @ u.T

    aligned = mobile_centered @ rotation
    return float(np.sqrt(np.mean(np.sum((aligned - target_centered) ** 2, axis=1))))


def valid_sample_indices(summary_path):
    with summary_path.open("r", encoding="utf-8") as handle:
        return [
            int(row["sample_idx"])
            for row in csv.DictReader(handle, delimiter="\t")
            if row.get("valid") == "True"
        ]


def sample_directory(run_dir, sample_idx):
    candidates = [
        run_dir / f"sample_{sample_idx:03d}",
        run_dir / f"sample_{sample_idx:04d}",
        run_dir / f"sample_{sample_idx}",
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"No sample directory for index {sample_idx} in {run_dir}")


def calculate_sample_rmsd(task):
    run_dir, sample_idx = task
    sample_dir = sample_directory(run_dir, sample_idx)
    return kabsch_rmsd(
        sample_dir / "initial.pdb",
        sample_dir / "final.pdb",
    )


def angles_to_features(angles, torsion_mask):
    features = torch.zeros(
        (*angles.shape[:2], angles.shape[2] * 4),
        dtype=angles.dtype,
    )
    for torsion_idx in range(angles.shape[2]):
        theta = angles[:, :, torsion_idx]
        valid = torsion_mask[:, :, torsion_idx].float()
        start = torsion_idx * 4
        features[:, :, start] = torch.sin(theta) * valid
        features[:, :, start + 1] = torch.cos(theta) * valid
        features[:, :, start + 2] = torch.sin(3 * theta) * valid
        features[:, :, start + 3] = torch.cos(3 * theta) * valid
    return features


def decode_coordinates(model, sample_data, features, batch_size):
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            stop = start + batch_size
            outputs.append(
                model(
                    residue_type_ids=sample_data["residue_type_ids"][start:stop],
                    position_ids=sample_data["position_ids"][start:stop],
                    torsion_features=features[start:stop],
                    torsion_mask=sample_data["torsion_mask"][start:stop],
                ).cpu()
            )
    return torch.cat(outputs)


def residue_atom_mask(residue_type_ids, max_atoms, template_path):
    atom_order = extract_residue_type_atom_order(str(template_path))
    counts = torch.zeros(max(AA_TO_ID.values()) + 1, dtype=torch.long)
    for residue_name, residue_id in AA_TO_ID.items():
        counts[residue_id] = len(atom_order[residue_name])
    atom_slots = torch.arange(max_atoms).view(1, 1, -1)
    return atom_slots < counts[residue_type_ids].unsqueeze(-1)


def aligned_rmsds(initial_coords, final_coords, atom_mask, valid_mask):
    rmsds = []
    for initial, final, atoms in zip(
        initial_coords[valid_mask],
        final_coords[valid_mask],
        atom_mask[valid_mask],
    ):
        mobile = initial[atoms].double()
        target = final[atoms].double()
        mobile -= mobile.mean(dim=0, keepdim=True)
        target -= target.mean(dim=0, keepdim=True)
        u, _, vh = torch.linalg.svd(mobile.T @ target)
        rotation = vh.T @ u.T
        if torch.det(rotation) < 0:
            vh[-1, :] *= -1
            rotation = vh.T @ u.T
        aligned = mobile @ rotation
        rmsds.append(torch.sqrt(torch.mean(torch.sum((aligned - target) ** 2, dim=1))))
    return torch.stack(rmsds).numpy()


def calculate_statistics(root, batch_size, template_path):
    rows = []
    for dataset in DATASETS:
        model = PeptideCoordinateDecoderLightning.load_from_checkpoint(
            DECODER_CHECKPOINTS[dataset],
            map_location="cpu",
        )
        model.eval()
        model.freeze()
        initial_coords = None
        atom_mask = None

        for learning_rate in LEARNING_RATES:
            for steps in STEPS:
                run_dir = root / dataset / f"lr{learning_rate}_steps{steps}"
                sample_data = torch.load(
                    run_dir / "samples.pt",
                    map_location="cpu",
                    weights_only=False,
                )
                if initial_coords is None:
                    initial_features = angles_to_features(
                        sample_data["initial_angles"],
                        sample_data["torsion_mask"],
                    )
                    initial_coords = decode_coordinates(
                        model,
                        sample_data,
                        initial_features,
                        batch_size,
                    )
                    atom_mask = residue_atom_mask(
                        sample_data["residue_type_ids"],
                        initial_coords.shape[2],
                        template_path,
                    )
                final_coords = decode_coordinates(
                    model,
                    sample_data,
                    sample_data["final_features"],
                    batch_size,
                )
                values = aligned_rmsds(
                    initial_coords,
                    final_coords,
                    atom_mask,
                    sample_data["valid_mask"].bool(),
                )
                rows.append(
                    {
                        "dataset": dataset,
                        "learning_rate": learning_rate,
                        "steps": steps,
                        "n_total": len(sample_data["valid_mask"]),
                        "n_valid": len(values),
                        "valid_percent": 100.0
                        * len(values)
                        / len(sample_data["valid_mask"]),
                        "mean_rmsd": values.mean(),
                        "min_rmsd": values.min(),
                        "max_rmsd": values.max(),
                    }
                )
                print(
                    f"{dataset} lr={learning_rate} steps={steps}: "
                    f"n={len(values)}, mean={values.mean():.3f} A",
                    flush=True,
                )
    return rows


def write_tsv(rows, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "dataset",
        "learning_rate",
        "steps",
        "n_total",
        "n_valid",
        "valid_percent",
        "mean_rmsd",
        "min_rmsd",
        "max_rmsd",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **row,
                    "valid_percent": f"{row['valid_percent']:.2f}",
                    "mean_rmsd": f"{row['mean_rmsd']:.6f}",
                    "min_rmsd": f"{row['min_rmsd']:.6f}",
                    "max_rmsd": f"{row['max_rmsd']:.6f}",
                }
            )


def plot_heatmaps(rows, output_path):
    lookup = {
        (row["dataset"], row["learning_rate"], row["steps"]): row for row in rows
    }
    all_means = np.asarray([row["mean_rmsd"] for row in rows])
    vmin, vmax = float(all_means.min()), float(all_means.max())

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8), constrained_layout=True)
    image = None
    for ax, (dataset, label) in zip(axes, DATASETS.items()):
        matrix = np.asarray(
            [
                [
                    lookup[(dataset, learning_rate, steps)]["mean_rmsd"]
                    for steps in STEPS
                ]
                for learning_rate in LEARNING_RATES
            ]
        )
        image = ax.imshow(matrix, cmap="YlGnBu", vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_title(label, fontweight="bold")
        ax.set_xlabel("Optimization steps")
        ax.set_ylabel("Learning rate")
        ax.set_xticks(range(len(STEPS)), labels=STEPS)
        ax.set_yticks(range(len(LEARNING_RATES)), labels=LEARNING_RATES)

        threshold = (vmin + vmax) / 2
        for row_idx, learning_rate in enumerate(LEARNING_RATES):
            for column_idx, steps in enumerate(STEPS):
                stats = lookup[(dataset, learning_rate, steps)]
                color = "white" if stats["mean_rmsd"] > threshold else "#17242b"
                ax.text(
                    column_idx,
                    row_idx,
                    (
                        f"{stats['mean_rmsd']:.2f}\n"
                        f"[{stats['min_rmsd']:.2f}, {stats['max_rmsd']:.2f}]\n"
                        f"{stats['valid_percent']:.2f}% valid"
                    ),
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=8,
                )

    colorbar = fig.colorbar(image, ax=axes, shrink=0.9, pad=0.025)
    colorbar.set_label(r"Mean initial-to-final RMSD ($\mathrm{\AA}$)")
    fig.text(
        0.5,
        -0.01,
        r"Cell labels: mean RMSD [minimum, maximum] in $\mathrm{\AA}$.",
        ha="center",
        fontsize=9,
    )
    fig.text(
        0.5,
        -0.06,
        "Valid percentages are computed over 2000 sampled conformations per configuration.",
        ha="center",
        fontsize=9,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".png"), dpi=300, bbox_inches="tight")


def main(args):
    table_output = Path(args.table_output)
    rows = calculate_statistics(
        Path(args.sample_root),
        args.batch_size,
        Path(args.template_path),
    )
    write_tsv(rows, table_output)
    plot_heatmaps(rows, Path(args.figure_output))
    print(f"Saved {args.figure_output}")
    print(f"Saved {args.table_output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Plot initial-to-final peptide RMSD across sampling settings."
    )
    parser.add_argument(
        "--sample_root",
        default="pdbs/low_energy/full_peptide_cv_best_sampling",
    )
    parser.add_argument(
        "--figure_output",
        default="figures/FullPeptide_InitialFinal_RMSD_Heatmaps.pdf",
    )
    parser.add_argument(
        "--table_output",
        default="figures/FullPeptide_InitialFinal_RMSD_Statistics.tsv",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=256,
        help="Coordinate-decoder inference batch size.",
    )
    parser.add_argument(
        "--template_path",
        default="dataset/template_full_aa.pdb",
    )
    main(parser.parse_args())
