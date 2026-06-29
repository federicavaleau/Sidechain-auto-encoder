import argparse
import csv
import math
import random
from collections import deque
from pathlib import Path

import torch
from tqdm import tqdm

from amino.data.chi_atoms import chi_atoms
from amino.data.peptide_dataset import PeptideStructureDataset
from amino.sampling.sample_low_energy_peptides import (
    angles_to_features,
    build_peptide_topology,
    feature_to_angles,
    validate_peptide_structures,
)
from amino.utils.utils import calculate_dihedral_angles, rotate_points


CHI_SLOTS = {
    "chi1": 2,
    "chi2": 3,
    "chi3": 4,
    "chi4": 5,
}


def sample_source_batch(dataset, batch_size, rng):
    indices = [rng.randrange(len(dataset)) for _ in range(batch_size)]
    return (
        torch.tensor(indices, dtype=torch.long),
        dataset.residue_type_ids[indices].clone(),
        dataset.position_ids[indices].clone(),
        dataset.torsion_features[indices].clone(),
        dataset.torsion_mask[indices].clone(),
        dataset.residue_coords[indices].clone(),
        dataset.residue_atom_mask[indices].clone(),
    )


def build_rotation_context(residue_type_ids, atom_order_map, aa_to_id):
    inv_aa = {idx: aa for aa, idx in aa_to_id.items()}
    residue_names = [inv_aa[idx] for idx in residue_type_ids.tolist()]
    topology = build_peptide_topology(residue_type_ids, atom_order_map, aa_to_id)

    flat_to_slot = []
    atom_lookup = {}
    for residue_idx, residue_name in enumerate(residue_names):
        for atom_idx, atom_name in enumerate(atom_order_map[residue_name]):
            flat_idx = len(flat_to_slot)
            flat_to_slot.append((residue_idx, atom_idx))
            atom_lookup[(residue_idx, atom_name)] = flat_idx

    adjacency = [[] for _ in flat_to_slot]
    for bond in topology.bonds():
        i = bond.atom1.index
        j = bond.atom2.index
        adjacency[i].append(j)
        adjacency[j].append(i)

    return {
        "residue_names": residue_names,
        "flat_to_slot": flat_to_slot,
        "atom_lookup": atom_lookup,
        "adjacency": adjacency,
    }


def flatten_coords(coords, flat_to_slot):
    return torch.stack([coords[res_idx, atom_idx] for res_idx, atom_idx in flat_to_slot])


def unflatten_coords(flat_coords, coords, flat_to_slot):
    out = coords.clone()
    for flat_idx, (res_idx, atom_idx) in enumerate(flat_to_slot):
        out[res_idx, atom_idx] = flat_coords[flat_idx]
    return out


def connected_component_after_cut(adjacency, start, cut_edge):
    cut_edge = frozenset(cut_edge)
    visited = set()
    queue = deque([start])
    while queue:
        node = queue.popleft()
        if node in visited:
            continue
        visited.add(node)
        for neighbor in adjacency[node]:
            if frozenset({node, neighbor}) == cut_edge:
                continue
            if neighbor not in visited:
                queue.append(neighbor)
    return visited


def random_angle(generator):
    return torch.rand((), generator=generator, dtype=torch.float32) * (2 * math.pi) - math.pi


def perturb_sidechain_chis(
    residue_type_ids,
    torsion_features,
    torsion_mask,
    coords,
    atom_order_map,
    aa_to_id,
    generator,
    context_cache,
):
    sequence_key = tuple(residue_type_ids.tolist())
    if sequence_key not in context_cache:
        context_cache[sequence_key] = build_rotation_context(
            residue_type_ids=residue_type_ids,
            atom_order_map=atom_order_map,
            aa_to_id=aa_to_id,
        )
    context = context_cache[sequence_key]

    flat_coords = flatten_coords(coords, context["flat_to_slot"])
    angles = feature_to_angles(
        torsion_features.unsqueeze(0),
        torsion_mask.unsqueeze(0),
    )[0]

    metrics = {
        "chi_attempts": 0,
        "chi_rotations": 0,
        "chi_skipped_missing_atoms": 0,
        "chi_skipped_ring_or_backbone": 0,
    }

    for residue_idx, residue_name in enumerate(context["residue_names"]):
        for chi_name, torsion_slot in CHI_SLOTS.items():
            if not torsion_mask[residue_idx, torsion_slot]:
                continue
            if residue_name not in chi_atoms[chi_name]:
                continue

            definition = chi_atoms[chi_name][residue_name]
            if len(definition) < 5 or not definition[4]:
                metrics["chi_skipped_ring_or_backbone"] += 1
                continue

            atom_names = definition[:4]
            lookup_keys = [(residue_idx, atom_name) for atom_name in atom_names]
            if any(key not in context["atom_lookup"] for key in lookup_keys):
                metrics["chi_skipped_missing_atoms"] += 1
                continue

            atom_indices = [context["atom_lookup"][key] for key in lookup_keys]
            atom_a, atom_b, atom_c, atom_d = atom_indices
            metrics["chi_attempts"] += 1

            rotating_atoms = connected_component_after_cut(
                adjacency=context["adjacency"],
                start=atom_d,
                cut_edge={atom_b, atom_c},
            )
            if atom_a in rotating_atoms or atom_b in rotating_atoms:
                metrics["chi_skipped_ring_or_backbone"] += 1
                continue

            rotating_indices = torch.tensor(sorted(rotating_atoms), dtype=torch.long)
            current_angle = calculate_dihedral_angles(
                flat_coords[torch.tensor(atom_indices)].unsqueeze(0)
            )[0]
            target_angle = random_angle(generator)
            delta = target_angle - current_angle

            flat_coords[rotating_indices] = rotate_points(
                points=flat_coords[rotating_indices],
                B=flat_coords[atom_b],
                C=flat_coords[atom_c],
                theta=delta,
            )
            angles[residue_idx, torsion_slot] = target_angle
            metrics["chi_rotations"] += 1

    updated_coords = unflatten_coords(flat_coords, coords, context["flat_to_slot"])
    updated_features = angles_to_features(
        angles.unsqueeze(0),
        torsion_mask.unsqueeze(0),
    )[0]
    return updated_features, angles, updated_coords, metrics


def append_selected(storage, batch, keep_indices):
    for key, tensor in batch.items():
        if key not in storage:
            storage[key] = []
        storage[key].append(tensor[keep_indices].cpu())


def truncate_storage(storage, target_size):
    return {
        key: torch.cat(chunks, dim=0)[:target_size]
        for key, chunks in storage.items()
    }


def write_metrics(path, metrics):
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["metric", "value"])
        for key, value in metrics.items():
            writer.writerow([key, value])


def create_synthetic_dataset(args):
    rng = random.Random(args.seed)
    torch_generator = torch.Generator().manual_seed(args.seed)

    dataset = PeptideStructureDataset(
        data_path=args.data_path,
        zip_path=args.zip_path,
        template_path=args.template_path,
        chain_id=args.chain_id,
    )
    context_cache = {}
    storage = {}

    total_candidates = 0
    total_valid = 0
    totals = {
        "num_clashes_bonded": 0,
        "num_clashes_unbonded": 0,
        "bonded_violations": 0,
        "unbonded_violations": 0,
        "chi_attempts": 0,
        "chi_rotations": 0,
        "chi_skipped_missing_atoms": 0,
        "chi_skipped_ring_or_backbone": 0,
    }
    max_candidates = args.max_candidates or args.num_samples * args.max_candidate_factor

    progress = tqdm(total=args.num_samples, desc="valid synthetic peptides")
    while total_valid < args.num_samples and total_candidates < max_candidates:
        (
            source_indices,
            residue_type_ids,
            position_ids,
            torsion_features,
            torsion_mask,
            coords,
            atom_mask,
        ) = sample_source_batch(dataset=dataset, batch_size=args.batch_size, rng=rng)

        generated_features = torch.zeros_like(torsion_features)
        generated_angles = torch.zeros_like(torsion_mask, dtype=torch.float32)
        generated_coords = torch.zeros_like(coords)

        for sample_idx in range(residue_type_ids.shape[0]):
            features_i, angles_i, coords_i, rotation_metrics = perturb_sidechain_chis(
                residue_type_ids=residue_type_ids[sample_idx],
                torsion_features=torsion_features[sample_idx],
                torsion_mask=torsion_mask[sample_idx],
                coords=coords[sample_idx],
                atom_order_map=dataset.atom_order_map,
                aa_to_id=dataset.aa_to_id,
                generator=torch_generator,
                context_cache=context_cache,
            )
            generated_features[sample_idx] = features_i
            generated_angles[sample_idx] = angles_i
            generated_coords[sample_idx] = coords_i
            for key, value in rotation_metrics.items():
                totals[key] += value

        valid_mask, _, validity_metrics = validate_peptide_structures(
            residue_type_ids_batch=residue_type_ids,
            coords_batch=generated_coords,
            atom_order_map=dataset.atom_order_map,
            aa_to_id=dataset.aa_to_id,
            bonded_cutoff=args.bonded_cutoff,
            unbonded_cutoff=args.unbonded_cutoff,
        )

        total_candidates += residue_type_ids.shape[0]
        totals["num_clashes_bonded"] += validity_metrics["num_clashes_bonded"]
        totals["num_clashes_unbonded"] += validity_metrics["num_clashes_unbonded"]
        totals["bonded_violations"] += validity_metrics["bonded_violations"]
        totals["unbonded_violations"] += validity_metrics["unbonded_violations"]

        keep_indices = torch.where(valid_mask)[0]
        if keep_indices.numel() == 0:
            continue

        append_selected(
            storage,
            {
                "source_indices": source_indices,
                "residue_type_ids": residue_type_ids,
                "position_ids": position_ids,
                "torsion_features": generated_features,
                "torsion_mask": torsion_mask,
                "torsion_angles": generated_angles,
                "residue_coords": generated_coords,
                "residue_atom_mask": atom_mask,
            },
            keep_indices,
        )
        num_added = min(keep_indices.numel(), args.num_samples - total_valid)
        total_valid += keep_indices.numel()
        progress.update(num_added)

    progress.close()

    if total_valid < args.num_samples:
        raise RuntimeError(
            f"Only generated {total_valid} valid peptides from {total_candidates} "
            f"candidates. Increase --max_candidates or --max_candidate_factor."
        )

    result = truncate_storage(storage, args.num_samples)
    result["aa_to_id"] = dataset.aa_to_id
    result["template_path"] = args.template_path
    result["generation_mode"] = "fixed_backbone_random_chi_sidechains"

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, output_path)

    saved = result["residue_type_ids"].shape[0]
    metrics = {
        "target_valid_samples": args.num_samples,
        "saved_valid_samples": saved,
        "total_candidates": total_candidates,
        "valid_fraction": saved / total_candidates,
        "discard_fraction": 1.0 - (saved / total_candidates),
        "unique_sequence_contexts": len(context_cache),
        **totals,
    }
    metrics_path = output_path.with_suffix(".metrics.tsv")
    write_metrics(metrics_path, metrics)

    print(f"Wrote synthetic peptide dataset to {output_path}")
    print(f"Wrote metrics to {metrics_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Generate synthetic full peptides by keeping real peptide backbones fixed "
            "and randomly rotating valid sidechain chi angles."
        )
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default="dataset/full_peptides/processed/peptides_len9_tokens.pt",
    )
    parser.add_argument(
        "--zip_path",
        type=str,
        default="dataset/pdb.zip",
    )
    parser.add_argument(
        "--template_path",
        type=str,
        default="dataset/template_full_aa.pdb",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="dataset/synth/full_peptides/processed/peptides_len9_synth_200k.pt",
    )
    parser.add_argument("--chain_id", type=str, default="P")
    parser.add_argument("--num_samples", type=int, default=200000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bonded_cutoff", type=float, default=3.0)
    parser.add_argument("--unbonded_cutoff", type=float, default=2.0)
    parser.add_argument("--max_candidates", type=int, default=None)
    parser.add_argument("--max_candidate_factor", type=int, default=20)
    args = parser.parse_args()
    create_synthetic_dataset(args)
