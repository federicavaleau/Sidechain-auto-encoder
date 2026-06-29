import argparse
from pathlib import Path

import torch

from amino.energy.full_peptide_to_energy import calculate_energy, shard_items
from amino.utils.utils import extract_residue_type_atom_order


def build_peptide_pdb_text(residue_type_ids, coords, atom_order_map, aa_to_id, chain_id="A"):
    inv_aa = {idx: aa for aa, idx in aa_to_id.items()}
    lines = []
    serial = 1
    for residue_idx, residue_type_id in enumerate(residue_type_ids.tolist()):
        residue_name = inv_aa[residue_type_id]
        atom_names = atom_order_map[residue_name]
        for atom_name, atom_coord in zip(atom_names, coords[residue_idx, : len(atom_names)]):
            x, y, z = atom_coord.tolist()
            element = atom_name[0]
            lines.append(
                f"ATOM  {serial:5d} {atom_name:4s} "
                f"{residue_name:3s} {chain_id:1s}"
                f"{residue_idx + 1:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}"
                f"  1.00  0.00          {element:>2s}"
            )
            serial += 1
    lines.append("TER".ljust(80))
    lines.append("END".ljust(80))
    return "\n".join(line if len(line) >= 80 else line.ljust(80) for line in lines) + "\n"


def build_items(data, atom_order_map, chain_id):
    residue_type_ids = data["residue_type_ids"].long()
    coords = data["residue_coords"].float()
    aa_to_id = data["aa_to_id"]
    inv_aa = {idx: aa for aa, idx in aa_to_id.items()}

    items = []
    for idx in range(residue_type_ids.shape[0]):
        sequence = [inv_aa[res_id] for res_id in residue_type_ids[idx].tolist()]
        items.append(
            {
                "member": f"synthetic_{idx:06d}",
                "synthetic_index": idx,
                "sequence_3": "-".join(sequence),
                "sequence_len": len(sequence),
                "pdb_text": build_peptide_pdb_text(
                    residue_type_ids=residue_type_ids[idx],
                    coords=coords[idx],
                    atom_order_map=atom_order_map,
                    aa_to_id=aa_to_id,
                    chain_id=chain_id,
                ),
            }
        )
    return items


def write_metadata(items, failures, output_path):
    failure_map = {idx: error for idx, error in failures}
    meta_path = output_path.with_suffix(output_path.suffix + ".meta.tsv")
    with open(meta_path, "w", encoding="utf-8") as handle:
        handle.write("index\tsynthetic_index\tmember\tsequence_3\tstatus\terror\n")
        for local_idx, item in enumerate(items):
            status = "failed" if local_idx in failure_map else "ok"
            error = failure_map.get(local_idx, "")
            handle.write(
                f"{local_idx}\t{item['synthetic_index']}\t{item['member']}\t"
                f"{item['sequence_3']}\t{status}\t{error}\n"
            )
    return meta_path


def main():
    parser = argparse.ArgumentParser(
        description="Calculate OpenMM energies for synthetic full-peptide tensor data."
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default="dataset/synth/full_peptides/processed/peptides_len9_synth_200k.pt",
    )
    parser.add_argument(
        "--template_path",
        type=str,
        default="dataset/template_full_aa.pdb",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="dataset/synth/full_peptides/energy/peptides_len9_synth_200k.pt",
    )
    parser.add_argument("--chain_id", type=str, default="A")
    parser.add_argument("--max_workers", type=int, default=16)
    parser.add_argument("--minimize_steps", type=int, default=0)
    parser.add_argument("--platform", type=str, default="CPU")
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument("--shard_count", type=int, default=1)
    args = parser.parse_args()

    data = torch.load(args.data_path, map_location="cpu", weights_only=True)
    required = ["residue_type_ids", "residue_coords", "aa_to_id"]
    missing = [key for key in required if key not in data]
    if missing:
        raise KeyError(f"Missing required keys in {args.data_path}: {missing}")

    atom_order_map = extract_residue_type_atom_order(args.template_path)
    items = build_items(data=data, atom_order_map=atom_order_map, chain_id=args.chain_id)
    items = shard_items(
        items=items,
        shard_index=args.shard_index,
        shard_count=args.shard_count,
    )

    key_to_col, energy_tensor, failures = calculate_energy(
        items=items,
        max_workers=args.max_workers,
        minimize_steps=args.minimize_steps,
        platform=args.platform,
    )

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save((key_to_col, energy_tensor), output_path)
    meta_path = write_metadata(items, failures, output_path)

    print(f"Saved energies to {output_path}")
    print(f"Saved metadata to {meta_path}")
    print(f"Failures: {len(failures)} / {len(items)}")


if __name__ == "__main__":
    main()
