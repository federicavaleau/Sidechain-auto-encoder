import argparse
import csv
import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parents[2]))


def extract_residue_type_atom_order(pdb_file):
    residue_atom_order = {}
    current_residue_key = None
    current_residue_name = None
    current_atoms = []

    def flush_current():
        if current_residue_name is not None and current_residue_name not in residue_atom_order:
            residue_atom_order[current_residue_name] = current_atoms.copy()

    with open(pdb_file, "r", encoding="utf-8") as handle:
        for line in handle:
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            atom_name = line[12:16].strip()
            residue_name = line[17:20].strip()
            chain_id = line[21].strip()
            residue_id = line[22:27].strip()
            residue_key = (chain_id, residue_id, residue_name)
            if residue_key != current_residue_key:
                flush_current()
                current_residue_key = residue_key
                current_residue_name = residue_name
                current_atoms = []
            if atom_name not in current_atoms:
                current_atoms.append(atom_name)
    flush_current()
    return residue_atom_order

def write_peptide_pdb(residue_type_ids, coords, atom_order_map, aa_to_id, out_path, chain_id="A"):
    inv_aa = {idx: aa for aa, idx in aa_to_id.items()}
    serial = 1
    with open(out_path, "w", encoding="utf-8") as handle:
        for residue_idx, residue_type_id in enumerate(residue_type_ids.tolist()):
            residue_name = inv_aa[residue_type_id]
            atom_names = atom_order_map[residue_name]
            for atom_name, atom_coord in zip(atom_names, coords[residue_idx, : len(atom_names)]):
                x, y, z = atom_coord.tolist()
                element = atom_name[0]
                handle.write(
                    f"ATOM  {serial:5d} {atom_name:4s} "
                    f"{residue_name:3s} {chain_id:1s}"
                    f"{residue_idx + 1:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}"
                    f"  1.00  0.00          {element:>2s}\n"
                )
                serial += 1
        handle.write("TER\nEND\n")


def filter_tensor_data(data, keep_mask):
    filtered = {}
    num_samples = keep_mask.shape[0]
    for key, value in data.items():
        if torch.is_tensor(value) and value.shape[:1] == (num_samples,):
            filtered[key] = value[keep_mask]
        else:
            filtered[key] = value
    return filtered


def iqr_keep_mask(energy):
    finite = torch.isfinite(energy)
    valid_energy = energy.clone()
    valid_energy[~finite] = float("nan")
    q1 = torch.nanquantile(valid_energy, 0.25, dim=0)
    q3 = torch.nanquantile(valid_energy, 0.75, dim=0)
    iqr = q3 - q1
    upper_bound = q3 + 4 * iqr
    keep_mask = torch.isfinite(valid_energy).all(dim=1) & (valid_energy <= upper_bound).all(dim=1)
    return keep_mask, upper_bound


def write_metrics(path, metrics):
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["metric", "value"])
        for key, value in metrics.items():
            writer.writerow([key, value])


def export_top_lj_pdbs(data, lj_values, atom_order_map, output_dir, top_k):
    output_dir.mkdir(parents=True, exist_ok=True)
    top_values, top_indices = torch.topk(lj_values, k=min(top_k, lj_values.numel()))
    for rank, (idx, lj_value) in enumerate(zip(top_indices.tolist(), top_values.tolist()), start=1):
        out_path = output_dir / f"rank_{rank:02d}_sample_{idx:06d}_LJ_{lj_value:.3f}.pdb"
        write_peptide_pdb(
            residue_type_ids=data["residue_type_ids"][idx],
            coords=data["residue_coords"][idx],
            atom_order_map=atom_order_map,
            aa_to_id=data["aa_to_id"],
            out_path=out_path,
            chain_id="A",
        )


def main(args):
    data = torch.load(args.data_path, map_location="cpu", weights_only=True)
    key_to_col, energy = torch.load(args.energy_path, map_location="cpu", weights_only=True)
    if energy.shape[0] != data["residue_type_ids"].shape[0]:
        raise ValueError(
            f"Data/energy length mismatch: data={data['residue_type_ids'].shape[0]}, "
            f"energy={energy.shape[0]}"
        )
    if "LJForce" not in key_to_col:
        raise KeyError("LJForce not found in energy key_to_col")

    lj_values = energy[:, key_to_col["LJForce"]]
    finite_lj = torch.isfinite(lj_values)
    keep_mask = finite_lj & (lj_values <= args.max_lj)
    iqr_removed = 0
    iqr_upper_bound = None
    if args.apply_iqr:
        iqr_mask_subset, iqr_upper_bound = iqr_keep_mask(energy[keep_mask])
        combined_keep_mask = torch.zeros_like(keep_mask)
        combined_keep_mask[torch.where(keep_mask)[0]] = iqr_mask_subset
        iqr_removed = int((keep_mask.sum() - combined_keep_mask.sum()).item())
        keep_mask = combined_keep_mask

    atom_order_map = extract_residue_type_atom_order(args.template_path)
    export_top_lj_pdbs(
        data=data,
        lj_values=lj_values,
        atom_order_map=atom_order_map,
        output_dir=Path(args.top_lj_pdb_dir),
        top_k=args.top_k,
    )

    filtered_data = filter_tensor_data(data, keep_mask)
    filtered_energy = energy[keep_mask]
    filtered_data["energy"] = filtered_energy
    filtered_data["energy_key_to_col"] = key_to_col

    output_data_path = Path(args.output_data_path)
    output_energy_path = Path(args.output_energy_path)
    output_data_path.parent.mkdir(parents=True, exist_ok=True)
    output_energy_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(filtered_data, output_data_path)
    torch.save((key_to_col, filtered_energy), output_energy_path)

    metrics = {
        "input_samples": int(energy.shape[0]),
        "max_lj": args.max_lj,
        "finite_lj_samples": int(finite_lj.sum().item()),
        "apply_iqr": args.apply_iqr,
        "iqr_removed_after_lj": iqr_removed,
        "kept_samples": int(keep_mask.sum().item()),
        "removed_samples": int((~keep_mask).sum().item()),
        "kept_fraction": float(keep_mask.float().mean().item()),
        "input_lj_min": float(lj_values[finite_lj].min().item()),
        "input_lj_max": float(lj_values[finite_lj].max().item()),
        "output_data_path": str(output_data_path),
        "output_energy_path": str(output_energy_path),
        "top_lj_pdb_dir": args.top_lj_pdb_dir,
    }
    if iqr_upper_bound is not None:
        for force_name, col in key_to_col.items():
            metrics[f"iqr_upper_bound_{force_name}"] = float(iqr_upper_bound[col].item())
    metrics_path = output_data_path.with_suffix(".metrics.tsv")
    write_metrics(metrics_path, metrics)

    print(f"Kept {metrics['kept_samples']} / {metrics['input_samples']} samples")
    print(f"Wrote filtered data to {output_data_path}")
    print(f"Wrote filtered energy to {output_energy_path}")
    print(f"Wrote top LJ PDBs to {args.top_lj_pdb_dir}")
    print(f"Wrote metrics to {metrics_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Filter full-peptide synthetic data by LJForce and export worst-LJ PDBs."
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default="dataset/synth/high_energy_5/full_peptides/processed/peptides_len9_synth_200k.pt",
    )
    parser.add_argument(
        "--energy_path",
        type=str,
        default="dataset/synth/high_energy_5/full_peptides/energy/peptides_len9_synth_200k.pt",
    )
    parser.add_argument(
        "--template_path",
        type=str,
        default="dataset/template_full_aa.pdb",
    )
    parser.add_argument("--max_lj", type=float, default=1000.0)
    parser.add_argument("--apply_iqr", action="store_true")
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument(
        "--output_data_path",
        type=str,
        default="dataset/synth/high_energy_5_lj1000/full_peptides/processed/peptides_len9_synth_200k.pt",
    )
    parser.add_argument(
        "--output_energy_path",
        type=str,
        default="dataset/synth/high_energy_5_lj1000/full_peptides/energy/peptides_len9_synth_200k.pt",
    )
    parser.add_argument(
        "--top_lj_pdb_dir",
        type=str,
        default="pdbs/synth/high_energy_5_top_lj",
    )
    main(parser.parse_args())
