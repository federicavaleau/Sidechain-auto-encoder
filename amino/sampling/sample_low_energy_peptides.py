import argparse
import csv
import glob
import math
import random
import time
from collections import defaultdict
from functools import partial
from pathlib import Path

import torch
from openmm import Vec3
from openmm.app import Element, ForceField, Topology
from torch.optim.lr_scheduler import LambdaLR

from amino.data.peptide_dataset import PeptideTokenDataset
from amino.models.PeptideCoordinateDecoder import PeptideCoordinateDecoderLightning
from amino.models.PeptideEnergyPredictor import PeptideEnergyPredictorLightning
from amino.energy.energy import pdb_to_energy
from amino.utils.utils import create_clean_path, extract_residue_type_atom_order


def lr_lambda(current_step, constant_steps, total_steps):
    if current_step < constant_steps:
        return 1.0
    decay_steps = total_steps - constant_steps
    progress = (current_step - constant_steps) / max(1, decay_steps)
    return 0.5 * (1 + math.cos(math.pi * progress))


def feature_to_angles(torsion_features, torsion_mask):
    angles = torch.zeros(
        torsion_features.shape[0],
        torsion_features.shape[1],
        torsion_mask.shape[2],
        dtype=torsion_features.dtype,
    )
    for torsion_idx in range(torsion_mask.shape[2]):
        start = torsion_idx * 4
        sin_theta = torsion_features[:, :, start]
        cos_theta = torsion_features[:, :, start + 1]
        angles[:, :, torsion_idx] = torch.atan2(sin_theta, cos_theta)
    angles = angles * torsion_mask.float()
    return angles


def angles_to_features(angles, torsion_mask):
    features = torch.zeros(
        angles.shape[0],
        angles.shape[1],
        angles.shape[2] * 4,
        device=angles.device,
        dtype=angles.dtype,
    )
    for torsion_idx in range(angles.shape[2]):
        theta = angles[:, :, torsion_idx]
        start = torsion_idx * 4
        valid = torsion_mask[:, :, torsion_idx].float()
        features[:, :, start] = torch.sin(theta) * valid
        features[:, :, start + 1] = torch.cos(theta) * valid
        features[:, :, start + 2] = torch.sin(3 * theta) * valid
        features[:, :, start + 3] = torch.cos(3 * theta) * valid
    return features


def load_models(energy_checkpoint, decoder_checkpoint, device):
    energy_checkpoint = resolve_checkpoint(energy_checkpoint)
    decoder_checkpoint = resolve_checkpoint(decoder_checkpoint)
    energy_model = PeptideEnergyPredictorLightning.load_from_checkpoint(
        checkpoint_path=energy_checkpoint
    )
    decoder_model = PeptideCoordinateDecoderLightning.load_from_checkpoint(
        checkpoint_path=decoder_checkpoint
    )
    energy_model.eval()
    energy_model.freeze()
    energy_model.to(device)
    decoder_model.eval()
    decoder_model.freeze()
    decoder_model.to(device)
    return energy_model, decoder_model


def synchronize_if_cuda(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def write_timing_file(out_dir, args, device, timings):
    timing_path = out_dir / "timing.tsv"
    with open(timing_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["metric", "value"])
        writer.writerow(["device", str(device)])
        writer.writerow(["num_samples", args.num_samples])
        writer.writerow(["steps", args.steps])
        writer.writerow(["lr", args.lr])
        writer.writerow(["clash_weight", args.clash_weight])
        writer.writerow(["clash_frequency", args.clash_frequency])
        writer.writerow(["evaluate_openmm", int(args.evaluate_openmm)])
        writer.writerow(["timing_only", int(args.timing_only)])
        for key, value in timings.items():
            writer.writerow([key, f"{value:.6f}"])
    return timing_path


def resolve_checkpoint(path):
    if path.endswith(".ckpt"):
        return path
    matches = sorted(glob.glob(str(Path(path) / "**" / "*.ckpt"), recursive=True))
    if not matches:
        raise FileNotFoundError(f"No checkpoint files found under {path}")
    return matches[0]


def select_initial_batch(dataset, num_samples, init_mode, seed):
    rng = random.Random(seed)
    indices = [rng.randrange(len(dataset)) for _ in range(num_samples)]
    residue_type_ids = dataset.residue_type_ids[indices].clone()
    position_ids = dataset.position_ids[indices].clone()
    torsion_mask = dataset.torsion_mask[indices].clone()

    if init_mode == "dataset":
        init_angles = feature_to_angles(
            dataset.torsion_features[indices],
            torsion_mask,
        )
    elif init_mode == "random":
        init_angles = torch.empty(
            num_samples,
            dataset.peptide_length,
            dataset.num_torsions,
            dtype=torch.float32,
        ).uniform_(-math.pi, math.pi)
        init_angles = init_angles * torsion_mask.float()
    
    else:
        raise ValueError(f"Unsupported init_mode: {init_mode}")

    return indices, residue_type_ids, position_ids, torsion_mask, init_angles


def write_peptide_pdb(
    residue_type_ids,
    coords,
    atom_order_map,
    aa_to_id,
    out_path,
    chain_id="A",
):
    inv_aa = {idx: aa for aa, idx in aa_to_id.items()}
    serial = 1
    residue_number = 1
    with open(out_path, "w", encoding="utf-8") as handle:
        for residue_idx, residue_type_id in enumerate(residue_type_ids.tolist()):
            residue_name = inv_aa[residue_type_id]
            atom_names = atom_order_map[residue_name]
            residue_coords = coords[residue_idx]
            grouped = {}
            ordered_atom_names = []
            for atom_name, atom_coord in zip(atom_names, residue_coords[: len(atom_names)]):
                if atom_name not in grouped:
                    grouped[atom_name] = []
                    ordered_atom_names.append(atom_name)
                grouped[atom_name].append(atom_coord)
            for atom_name in ordered_atom_names:
                atom_coord = torch.stack(grouped[atom_name], dim=0).mean(dim=0)
                x, y, z = atom_coord.tolist()
                element = atom_name[0]
                line = (
                    f"ATOM  {serial:5d} {atom_name:4s} "
                    f"{residue_name:3s} {chain_id:1s}"
                    f"{residue_number:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}"
                    f"  1.00  0.00          {element:>2s}\n"
                )
                handle.write(line)
                serial += 1
            residue_number += 1
        handle.write("TER\n")
        handle.write("END\n")


def build_nonbonded_pair_mask(residue_type_ids_batch, atom_order_map, aa_to_id, device):
    inv_aa = {idx: aa for aa, idx in aa_to_id.items()}
    peptide_length = residue_type_ids_batch.shape[1]
    max_atoms = max(len(atoms) for atoms in atom_order_map.values())
    num_flat_atoms = peptide_length * max_atoms
    batch_masks = []

    for residue_type_ids in residue_type_ids_batch.detach().cpu():
        valid_atom_mask = torch.zeros(num_flat_atoms, dtype=torch.bool)
        compact_to_padded = []

        for residue_idx, residue_type_id in enumerate(residue_type_ids.tolist()):
            residue_name = inv_aa[residue_type_id]
            atom_count = len(atom_order_map[residue_name])
            for atom_idx in range(atom_count):
                padded_idx = residue_idx * max_atoms + atom_idx
                valid_atom_mask[padded_idx] = True
                compact_to_padded.append(padded_idx)

        pair_mask = valid_atom_mask[:, None] & valid_atom_mask[None, :]
        pair_mask &= torch.triu(torch.ones_like(pair_mask, dtype=torch.bool), diagonal=1)

        topology = build_peptide_topology(residue_type_ids, atom_order_map, aa_to_id)
        for bond in topology.bonds():
            padded_i = compact_to_padded[bond.atom1.index]
            padded_j = compact_to_padded[bond.atom2.index]
            pair_mask[padded_i, padded_j] = False
            pair_mask[padded_j, padded_i] = False

        batch_masks.append(pair_mask)

    return torch.stack(batch_masks, dim=0).to(device)


def differentiable_clash_loss(coords, nonbonded_pair_mask, cutoff=2.0, tau=0.1):
    flat_coords = coords.reshape(coords.shape[0], -1, 3)
    distances = torch.cdist(flat_coords, flat_coords).clamp(min=1e-6)
    selected_distances = distances[nonbonded_pair_mask]
    if selected_distances.numel() == 0:
        return coords.sum() * 0.0

    # Smooth hinge approximation of max(0, cutoff - distance).
    clash = torch.nn.functional.softplus((cutoff - selected_distances) / tau) * tau
    return (clash ** 2).mean()


def optimize_peptides(
    energy_model,
    decoder_model,
    residue_type_ids,
    position_ids,
    torsion_mask,
    init_angles,
    steps,
    lr,
    save_every,
    nonbonded_pair_mask=None,
    clash_weight=0.0,
    clash_frequency=0,
    clash_cutoff=2.0,
    clash_tau=0.1,
):
    device = init_angles.device
    angles = init_angles.clone().detach().to(device)
    angles.requires_grad_(True)

    optimizer = torch.optim.AdamW([angles], lr=lr)
    scheduler = LambdaLR(
        optimizer,
        lr_lambda=partial(
            lr_lambda,
            constant_steps=int(steps * 0.5),
            total_steps=steps,
        ),
    )

    trajectory = []
    energy_trajectory = []

    for step_idx in range(steps):
        optimizer.zero_grad()
        torsion_features = angles_to_features(angles, torsion_mask)
        pred_norm = energy_model(
            residue_type_ids=residue_type_ids,
            position_ids=position_ids,
            torsion_features=torsion_features,
            torsion_mask=torsion_mask,
        )
        pred_energy = pred_norm * energy_model.energy_std + energy_model.energy_mean
        energy_loss = pred_energy.sum(dim=1).mean()
        loss = energy_loss

        use_clash_loss = (
            nonbonded_pair_mask is not None
            and clash_weight > 0
            and clash_frequency > 0
            and step_idx % clash_frequency == 0
        )
        if use_clash_loss:
            coords = decoder_model(
                residue_type_ids=residue_type_ids,
                position_ids=position_ids,
                torsion_features=torsion_features,
                torsion_mask=torsion_mask,
            )
            clash_loss = differentiable_clash_loss(
                coords=coords,
                nonbonded_pair_mask=nonbonded_pair_mask,
                cutoff=clash_cutoff,
                tau=clash_tau,
            )
            loss = energy_loss + clash_weight * clash_loss

        loss.backward()
        if angles.grad is not None:
            angles.grad *= torsion_mask.float()
        optimizer.step()
        scheduler.step()
        with torch.no_grad():
            angles.data = ((angles.data + math.pi) % (2 * math.pi)) - math.pi
            angles.data *= torsion_mask.float()

        if step_idx % save_every == 0 or step_idx == steps - 1:
            with torch.no_grad():
                coords = decoder_model(
                    residue_type_ids=residue_type_ids,
                    position_ids=position_ids,
                    torsion_features=torsion_features,
                    torsion_mask=torsion_mask,
                )
            trajectory.append(coords.detach().cpu())
            energy_trajectory.append(pred_energy.detach().cpu())

    final_features = angles_to_features(angles, torsion_mask)
    with torch.no_grad():
        final_energy_norm = energy_model(
            residue_type_ids=residue_type_ids,
            position_ids=position_ids,
            torsion_features=final_features,
            torsion_mask=torsion_mask,
        )
        final_energy = (
            final_energy_norm * energy_model.energy_std + energy_model.energy_mean
        )
        final_coords = decoder_model(
            residue_type_ids=residue_type_ids,
            position_ids=position_ids,
            torsion_features=final_features,
            torsion_mask=torsion_mask,
        )

    return {
        "final_angles": angles.detach().cpu(),
        "final_features": final_features.detach().cpu(),
        "final_coords": final_coords.detach().cpu(),
        "final_energy": final_energy.detach().cpu(),
        "trajectory": trajectory,
        "energy_trajectory": energy_trajectory,
    }


def evaluate_openmm_energies(pdb_paths):
    forcefield = ForceField("charmm36.xml")
    energies = []
    for pdb_path in pdb_paths:
        energies.append(
            pdb_to_energy(
                pdbfile=str(pdb_path),
                forcefield=forcefield,
                minimize_steps=0,
                platform="CPU",
            )
        )
    return energies


def build_peptide_topology(residue_type_ids, atom_order_map, aa_to_id):
    inv_aa = {idx: aa for aa, idx in aa_to_id.items()}
    topology = Topology()
    chain = topology.addChain()
    for residue_type_id in residue_type_ids.tolist():
        residue_name = inv_aa[residue_type_id]
        residue = topology.addResidue(residue_name, chain)
        for atom_name in atom_order_map[residue_name]:
            topology.addAtom(atom_name, Element.getBySymbol(atom_name[0]), residue)
    topology.createStandardBonds()
    return topology


def flatten_peptide_coords(residue_type_ids, coords, atom_order_map, aa_to_id):
    inv_aa = {idx: aa for aa, idx in aa_to_id.items()}
    flat_coords = []
    for residue_idx, residue_type_id in enumerate(residue_type_ids.tolist()):
        residue_name = inv_aa[residue_type_id]
        atom_count = len(atom_order_map[residue_name])
        flat_coords.extend(coords[residue_idx, :atom_count].tolist())
    return flat_coords


def compute_distance(pos1, pos2):
    dx = pos1.x - pos2.x
    dy = pos1.y - pos2.y
    dz = pos1.z - pos2.z
    return math.sqrt(dx**2 + dy**2 + dz**2)


def validate_peptide_structures(
    residue_type_ids_batch,
    coords_batch,
    atom_order_map,
    aa_to_id,
    bonded_cutoff=3.0,
    unbonded_cutoff=2.0,
):
    valid_mask = []
    sample_metrics = []

    for residue_type_ids, coords in zip(residue_type_ids_batch, coords_batch):
        topology = build_peptide_topology(residue_type_ids, atom_order_map, aa_to_id)
        positions = [
            Vec3(*pos) for pos in flatten_peptide_coords(residue_type_ids, coords, atom_order_map, aa_to_id)
        ]

        bonded_pairs = set()
        for bond in topology.bonds():
            bonded_pairs.add(frozenset({bond.atom1.index, bond.atom2.index}))

        has_bonded_clash = False
        has_unbonded_clash = False
        bonded_violations = 0
        unbonded_violations = 0
        discard = False

        num_atoms = len(positions)
        for i in range(num_atoms):
            for j in range(i + 1, num_atoms):
                distance = compute_distance(positions[i], positions[j])
                pair = frozenset({i, j})
                if pair in bonded_pairs:
                    if distance > bonded_cutoff:
                        discard = True
                        has_bonded_clash = True
                        bonded_violations += 1
                else:
                    if distance < unbonded_cutoff:
                        discard = True
                        has_unbonded_clash = True
                        unbonded_violations += 1

        valid_mask.append(not discard)
        sample_metrics.append(
            {
                "valid": not discard,
                "num_wrong_bonds": 0,
                "has_bonded_clash": int(has_bonded_clash),
                "has_unbonded_clash": int(has_unbonded_clash),
                "bonded_violations": bonded_violations,
                "unbonded_violations": unbonded_violations,
            }
        )

    aggregate = {
        "total_generated": len(sample_metrics),
        "num_discarded": sum(0 if m["valid"] else 1 for m in sample_metrics),
        "num_valid": sum(1 if m["valid"] else 0 for m in sample_metrics),
        "num_wrong_bonds": sum(m["num_wrong_bonds"] for m in sample_metrics),
        "num_clashes_bonded": sum(m["has_bonded_clash"] for m in sample_metrics),
        "num_clashes_unbonded": sum(m["has_unbonded_clash"] for m in sample_metrics),
        "bonded_violations": sum(m["bonded_violations"] for m in sample_metrics),
        "unbonded_violations": sum(m["unbonded_violations"] for m in sample_metrics),
    }
    return torch.tensor(valid_mask, dtype=torch.bool), sample_metrics, aggregate


def main(args):
    total_start = time.perf_counter()
    timings = {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    setup_start = time.perf_counter()
    dataset = PeptideTokenDataset(args.data_path)
    atom_order_map = extract_residue_type_atom_order(args.template_path)

    (
        source_indices,
        residue_type_ids,
        position_ids,
        torsion_mask,
        init_angles,
    ) = select_initial_batch(
        dataset=dataset,
        num_samples=args.num_samples,
        init_mode=args.init_mode,
        seed=args.seed,
    )

    residue_type_ids = residue_type_ids.to(device)
    position_ids = position_ids.to(device)
    torsion_mask = torsion_mask.to(device)
    init_angles = init_angles.to(device)

    energy_model, decoder_model = load_models(
        args.energy_checkpoint,
        args.decoder_checkpoint,
        device,
    )
    synchronize_if_cuda(device)
    timings["setup_seconds"] = time.perf_counter() - setup_start

    initial_eval_start = time.perf_counter()
    with torch.no_grad():
        initial_features = angles_to_features(init_angles, torsion_mask)
        initial_energy_norm = energy_model(
            residue_type_ids=residue_type_ids,
            position_ids=position_ids,
            torsion_features=initial_features,
            torsion_mask=torsion_mask,
        )
        initial_energy = (
            initial_energy_norm * energy_model.energy_std + energy_model.energy_mean
        ).detach().cpu()
        initial_coords = decoder_model(
            residue_type_ids=residue_type_ids,
            position_ids=position_ids,
            torsion_features=initial_features,
            torsion_mask=torsion_mask,
        ).detach().cpu()
    synchronize_if_cuda(device)
    timings["initial_eval_seconds"] = time.perf_counter() - initial_eval_start

    nonbonded_pair_mask = None
    if args.clash_weight > 0 and args.clash_frequency > 0:
        nonbonded_pair_mask = build_nonbonded_pair_mask(
            residue_type_ids_batch=residue_type_ids,
            atom_order_map=atom_order_map,
            aa_to_id=dataset.aa_to_id,
            device=device,
        )

    synchronize_if_cuda(device)
    optimize_start = time.perf_counter()
    results = optimize_peptides(
        energy_model=energy_model,
        decoder_model=decoder_model,
        residue_type_ids=residue_type_ids,
        position_ids=position_ids,
        torsion_mask=torsion_mask,
        init_angles=init_angles,
        steps=args.steps,
        lr=args.lr,
        save_every=args.save_every,
        nonbonded_pair_mask=nonbonded_pair_mask,
        clash_weight=args.clash_weight,
        clash_frequency=args.clash_frequency,
        clash_cutoff=args.clash_cutoff,
        clash_tau=args.clash_tau,
    )
    synchronize_if_cuda(device)
    timings["optimize_seconds"] = time.perf_counter() - optimize_start

    out_dir = Path(args.output_dir)
    create_clean_path(str(out_dir))

    if args.timing_only:
        timings["total_seconds"] = time.perf_counter() - total_start
        timing_path = write_timing_file(out_dir, args, device, timings)
        print(f"Timing written to {timing_path}")
        for key, value in timings.items():
            print(f"{key}: {value:.3f} s")
        return

    residue_type_ids_cpu = residue_type_ids.detach().cpu()
    energy_types = list(energy_model.energy_types)
    validate_start = time.perf_counter()
    valid_mask, validity_rows, validity_metrics = validate_peptide_structures(
        residue_type_ids_batch=residue_type_ids_cpu,
        coords_batch=results["final_coords"],
        atom_order_map=atom_order_map,
        aa_to_id=dataset.aa_to_id,
    )
    timings["validate_seconds"] = time.perf_counter() - validate_start

    write_pdb_start = time.perf_counter()
    pdb_paths = []
    for sample_idx in range(args.num_samples):
        sample_dir = out_dir / f"sample_{sample_idx:03d}"
        sample_dir.mkdir(parents=True, exist_ok=True)
        initial_pdb = sample_dir / "initial.pdb"
        final_pdb = sample_dir / "final.pdb"
        write_peptide_pdb(
            residue_type_ids=residue_type_ids_cpu[sample_idx],
            coords=initial_coords[sample_idx],
            atom_order_map=atom_order_map,
            aa_to_id=dataset.aa_to_id,
            out_path=initial_pdb,
            chain_id=args.output_chain_id,
        )
        write_peptide_pdb(
            residue_type_ids=residue_type_ids_cpu[sample_idx],
            coords=results["final_coords"][sample_idx],
            atom_order_map=atom_order_map,
            aa_to_id=dataset.aa_to_id,
            out_path=final_pdb,
            chain_id=args.output_chain_id,
        )
        pdb_paths.append(final_pdb)

        if args.save_trajectory:
            for traj_idx, coords in enumerate(results["trajectory"]):
                write_peptide_pdb(
                    residue_type_ids=residue_type_ids_cpu[sample_idx],
                    coords=coords[sample_idx],
                    atom_order_map=atom_order_map,
                    aa_to_id=dataset.aa_to_id,
                    out_path=sample_dir / f"step_{traj_idx:03d}.pdb",
                    chain_id=args.output_chain_id,
                )
    timings["write_pdb_seconds"] = time.perf_counter() - write_pdb_start

    openmm_energies = None
    openmm_start = time.perf_counter()
    if args.evaluate_openmm:
        openmm_energies = [None] * args.num_samples
        valid_indices = [idx for idx, is_valid in enumerate(valid_mask.tolist()) if is_valid]
        if valid_indices:
            valid_pdbs = [pdb_paths[idx] for idx in valid_indices]
            evaluated = evaluate_openmm_energies(valid_pdbs)
            for idx, energy_dict in zip(valid_indices, evaluated):
                openmm_energies[idx] = energy_dict
    timings["openmm_seconds"] = time.perf_counter() - openmm_start

    write_summary_start = time.perf_counter()
    summary_path = out_dir / "summary.tsv"
    with open(summary_path, "w", encoding="utf-8", newline="") as handle:
        fieldnames = ["sample_idx", "source_idx"]
        fieldnames.extend(
            [
                "valid",
                "num_wrong_bonds",
                "has_bonded_clash",
                "has_unbonded_clash",
                "bonded_violations",
                "unbonded_violations",
            ]
        )
        fieldnames.extend([f"init_pred_{name}" for name in energy_types])
        fieldnames.extend([f"pred_{name}" for name in energy_types])
        if openmm_energies is not None:
            openmm_names = set()
            for item in openmm_energies:
                if item is not None:
                    openmm_names.update(item.keys())
            openmm_names = sorted(openmm_names)
            fieldnames.extend([f"openmm_{name}" for name in openmm_names])
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for sample_idx in range(args.num_samples):
            row = {
                "sample_idx": sample_idx,
                "source_idx": source_indices[sample_idx],
            }
            row.update(validity_rows[sample_idx])
            for energy_name, value in zip(
                energy_types, initial_energy[sample_idx].tolist()
            ):
                row[f"init_pred_{energy_name}"] = value
            for energy_name, value in zip(
                energy_types, results["final_energy"][sample_idx].tolist()
            ):
                row[f"pred_{energy_name}"] = value
            if openmm_energies is not None:
                if openmm_energies[sample_idx] is None:
                    for energy_name in openmm_names:
                        row[f"openmm_{energy_name}"] = "inf"
                else:
                    for energy_name in openmm_names:
                        row[f"openmm_{energy_name}"] = openmm_energies[sample_idx][energy_name]
            writer.writerow(row)

    metrics_path = out_dir / "validity_metrics.tsv"
    with open(metrics_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["metric", "value"])
        for key, value in validity_metrics.items():
            writer.writerow([key, value])
        total = max(1, validity_metrics["total_generated"])
        writer.writerow(["discard_fraction", validity_metrics["num_discarded"] / total])
        writer.writerow(["valid_fraction", validity_metrics["num_valid"] / total])
        writer.writerow(
            ["bonded_clash_fraction", validity_metrics["num_clashes_bonded"] / total]
        )
        writer.writerow(
            ["unbonded_clash_fraction", validity_metrics["num_clashes_unbonded"] / total]
        )
    timings["write_summary_seconds"] = time.perf_counter() - write_summary_start

    save_start = time.perf_counter()
    torch.save(
        {
            "source_indices": torch.tensor(source_indices, dtype=torch.long),
            "residue_type_ids": residue_type_ids.detach().cpu(),
            "position_ids": position_ids.detach().cpu(),
            "torsion_mask": torsion_mask.detach().cpu(),
            "initial_angles": init_angles.detach().cpu(),
            "initial_energy": initial_energy,
            "final_angles": results["final_angles"],
            "final_features": results["final_features"],
            "final_energy": results["final_energy"],
            "energy_types": energy_types,
            "valid_mask": valid_mask,
            "validity_rows": validity_rows,
            "validity_metrics": validity_metrics,
        },
        out_dir / "samples.pt",
    )
    timings["save_samples_seconds"] = time.perf_counter() - save_start
    timings["total_seconds"] = time.perf_counter() - total_start

    timing_path = write_timing_file(out_dir, args, device, timings)

    print(f"Wrote sampled peptides to {out_dir}")
    print(f"Summary written to {summary_path}")
    print(f"Validity metrics written to {metrics_path}")
    print(f"Timing written to {timing_path}")
    for key, value in timings.items():
        print(f"{key}: {value:.3f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Sample low-energy full peptides by gradient descent in torsion space."
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default="dataset/full_peptides/processed/peptides_len9_tokens.pt",
    )
    parser.add_argument("--template_path", type=str, default="dataset/template.pdb")
    parser.add_argument("--energy_checkpoint", type=str, required=True)
    parser.add_argument("--decoder_checkpoint", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="pdbs/low_energy/full_peptides")
    parser.add_argument("--num_samples", type=int, default=200)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--init_mode", choices=["dataset", "random", "single"], default="dataset")
    parser.add_argument("--save_every", type=int, default=50)
    parser.add_argument("--save_trajectory", action="store_true")
    parser.add_argument("--evaluate_openmm", action="store_true")
    parser.add_argument(
        "--timing_only",
        action="store_true",
        help="Only measure sampling time. Skips PDBs, summaries, samples.pt, and OpenMM.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_chain_id", type=str, default="A")
    parser.add_argument(
        "--clash_weight",
        type=float,
        default=0.0,
        help="Weight for optional differentiable nonbonded clash penalty. Disabled at 0.",
    )
    parser.add_argument(
        "--clash_frequency",
        type=int,
        default=0,
        help="Apply clash penalty every N steps. Disabled at 0.",
    )
    parser.add_argument(
        "--clash_cutoff",
        type=float,
        default=2.0,
        help="Nonbonded distance cutoff in Angstrom for clash penalty.",
    )
    parser.add_argument(
        "--clash_tau",
        type=float,
        default=0.1,
        help="Softplus temperature for smooth clash penalty.",
    )
    args = parser.parse_args()
    main(args)
