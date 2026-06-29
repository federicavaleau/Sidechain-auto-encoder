import argparse
import csv
import glob
from pathlib import Path

import torch


DEFAULT_FORCES = ["PeriodicTorsionForce", "LJForce", "CoulombForce"]


def load_energy_shards(pattern, index_column=None):
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No energy shards matched: {pattern}")

    all_indices = []
    all_energy = []
    reference_key_to_col = None

    for path in paths:
        key_to_col, energy = torch.load(path, map_location="cpu", weights_only=True)
        if reference_key_to_col is None:
            reference_key_to_col = key_to_col
        elif key_to_col != reference_key_to_col:
            raise ValueError(f"Energy key mismatch in shard {path}")

        if index_column is None:
            indices = torch.arange(energy.shape[0], dtype=torch.long)
        else:
            indices = read_meta_indices(Path(path).with_suffix(Path(path).suffix + ".meta.tsv"), index_column)
            if indices.numel() != energy.shape[0]:
                raise ValueError(
                    f"Metadata/energy length mismatch for {path}: "
                    f"{indices.numel()} metadata rows vs {energy.shape[0]} energy rows"
                )

        all_indices.append(indices)
        all_energy.append(energy)

    indices = torch.cat(all_indices, dim=0)
    energy = torch.cat(all_energy, dim=0)
    order = torch.argsort(indices)
    return reference_key_to_col, energy[order], indices[order]


def read_meta_indices(meta_path, index_column):
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing metadata file: {meta_path}")
    indices = []
    with open(meta_path, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if index_column not in reader.fieldnames:
            raise KeyError(f"Column {index_column!r} not found in {meta_path}")
        for row in reader:
            indices.append(int(row[index_column]))
    return torch.tensor(indices, dtype=torch.long)


def select_force_columns(key_to_col, forces):
    missing = [force for force in forces if force not in key_to_col]
    if missing:
        raise KeyError(f"Missing requested energy terms: {missing}")
    return torch.tensor([key_to_col[force] for force in forces], dtype=torch.long)


def filter_tensor_data(data, keep_mask):
    filtered = {}
    num_samples = keep_mask.shape[0]
    for key, value in data.items():
        if torch.is_tensor(value) and value.shape[:1] == (num_samples,):
            filtered[key] = value[keep_mask]
        else:
            filtered[key] = value
    return filtered


def write_metrics(path, metrics):
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["metric", "value"])
        for key, value in metrics.items():
            writer.writerow([key, value])


def main(args):
    forces = [force.strip() for force in args.forces.split(",") if force.strip()]

    pdb_key_to_col, pdb_energy, _ = load_energy_shards(args.pdb_energy_glob)
    synth_key_to_col, synth_energy, synth_indices = load_energy_shards(
        args.synth_energy_glob,
        index_column="synthetic_index",
    )

    synth_data = torch.load(args.synth_data_path, map_location="cpu", weights_only=True)
    num_synth = synth_data["residue_type_ids"].shape[0]
    if synth_energy.shape[0] != num_synth:
        raise ValueError(
            f"Synthetic data/energy length mismatch: data={num_synth}, energy={synth_energy.shape[0]}"
        )
    expected_indices = torch.arange(num_synth, dtype=torch.long)
    if not torch.equal(synth_indices, expected_indices):
        raise ValueError("Synthetic energy shards do not cover exactly indices 0..N-1")

    pdb_cols = select_force_columns(pdb_key_to_col, forces)
    synth_cols = select_force_columns(synth_key_to_col, forces)

    pdb_sum = pdb_energy[:, pdb_cols].sum(dim=1)
    synth_sum = synth_energy[:, synth_cols].sum(dim=1)
    pdb_sum = pdb_sum[torch.isfinite(pdb_sum)]
    finite_synth = torch.isfinite(synth_sum)

    cutoff_idx = int(pdb_sum.numel() * (args.percentile / 100.0))
    cutoff_idx = max(0, min(cutoff_idx, pdb_sum.numel() - 1))
    cutoff_energy = pdb_sum.sort().values[cutoff_idx]

    keep_mask = finite_synth & (synth_sum > cutoff_energy)
    filtered_data = filter_tensor_data(synth_data, keep_mask)
    filtered_energy = synth_energy[keep_mask]
    filtered_data["energy"] = filtered_energy
    filtered_data["energy_key_to_col"] = synth_key_to_col

    output_data_path = Path(args.output_data_path)
    output_energy_path = Path(args.output_energy_path)
    output_data_path.parent.mkdir(parents=True, exist_ok=True)
    output_energy_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(filtered_data, output_data_path)
    torch.save((synth_key_to_col, filtered_energy), output_energy_path)

    metrics = {
        "percentile": args.percentile,
        "forces": ",".join(forces),
        "pdb_samples": int(pdb_sum.numel()),
        "synth_samples": int(num_synth),
        "finite_synth_samples": int(finite_synth.sum().item()),
        "cutoff_energy": float(cutoff_energy.item()),
        "kept_samples": int(keep_mask.sum().item()),
        "removed_samples": int((~keep_mask).sum().item()),
        "kept_fraction": float(keep_mask.float().mean().item()),
        "output_data_path": str(output_data_path),
        "output_energy_path": str(output_energy_path),
    }
    metrics_path = output_data_path.with_suffix(".metrics.tsv")
    write_metrics(metrics_path, metrics)

    print(f"PDB cutoff at {args.percentile}%: {cutoff_energy.item():.6f}")
    print(f"Kept {metrics['kept_samples']} / {metrics['synth_samples']} synthetic peptides")
    print(f"Wrote filtered data to {output_data_path}")
    print(f"Wrote filtered energy to {output_energy_path}")
    print(f"Wrote metrics to {metrics_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Filter synthetic full peptides using a real-PDB energy percentile cutoff, "
            "analogous to amino/data/high_energy_synth_data.py."
        )
    )
    parser.add_argument("--percentile", type=float, default=5.0)
    parser.add_argument(
        "--forces",
        type=str,
        default=",".join(DEFAULT_FORCES),
        help="Comma-separated energy terms used for the summed cutoff.",
    )
    parser.add_argument(
        "--synth_data_path",
        type=str,
        default="dataset/synth/full_peptides/processed/peptides_len9_synth_200k.pt",
    )
    parser.add_argument(
        "--synth_energy_glob",
        type=str,
        default="dataset/synth/full_peptides/energy/peptides_len9_synth_200k_shard*.pt",
    )
    parser.add_argument(
        "--pdb_energy_glob",
        type=str,
        default="dataset/full_peptides/energy/peptides_len9_shard*.pt",
    )
    parser.add_argument(
        "--output_data_path",
        type=str,
        default="dataset/synth/high_energy_5/full_peptides/processed/peptides_len9_synth_200k.pt",
    )
    parser.add_argument(
        "--output_energy_path",
        type=str,
        default="dataset/synth/high_energy_5/full_peptides/energy/peptides_len9_synth_200k.pt",
    )
    main(parser.parse_args())
