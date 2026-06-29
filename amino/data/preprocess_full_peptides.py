import argparse
import glob
import math
import zipfile
from pathlib import Path

import torch

from amino.data.chi_atoms import chi_atoms
from amino.utils.utils import calculate_dihedral_angles, extract_atom_order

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
NUM_TORSIONS = 6  # phi, psi, chi1, chi2, chi3, chi4


def compute_dihedral(coords):
    pts = torch.tensor(coords, dtype=torch.float32).unsqueeze(0)
    return calculate_dihedral_angles(pts).item()


def angle_embedding(angle):
    return [
        math.sin(angle),
        math.cos(angle),
        math.sin(3 * angle),
        math.cos(3 * angle),
    ]


def load_energy_map(energy_glob):
    energy_files = sorted(glob.glob(energy_glob))
    if not energy_files:
        raise FileNotFoundError(f"No energy files matched: {energy_glob}")

    member_to_energy = {}
    canonical_key_to_col = None
    for energy_file in energy_files:
        meta_file = energy_file + ".meta.tsv"
        if not Path(meta_file).exists():
            raise FileNotFoundError(f"Missing metadata file for {energy_file}")

        key_to_col, energy_tensor = torch.load(energy_file, weights_only=True)
        if canonical_key_to_col is None:
            canonical_key_to_col = key_to_col
        elif canonical_key_to_col != key_to_col:
            raise ValueError("Energy shards have inconsistent key_to_col mappings")

        with open(meta_file, "r", encoding="utf-8") as f:
            next(f)  # header
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 5:
                    continue
                idx = int(parts[0])
                member = parts[1]
                status = parts[3]
                if status != "ok":
                    continue
                member_to_energy[member] = energy_tensor[idx]
    return canonical_key_to_col, member_to_energy


def parse_peptide_chain(pdb_text, chain_id):
    residues = []
    current_key = None
    current = None

    for line in pdb_text.splitlines():
        if not line.startswith("ATOM"):
            continue
        if len(line) < 54:
            continue
        if line[21].strip() != chain_id:
            continue

        altloc = line[16].strip()
        if altloc not in ("", "A"):
            continue

        resname = line[17:20].strip()
        resid = line[22:27].strip()
        atom_name = line[12:16].strip()
        x = float(line[30:38])
        y = float(line[38:46])
        z = float(line[46:54])
        try:
            occupancy = float(line[54:60])
        except ValueError:
            occupancy = 0.0

        key = (resname, resid)
        if key != current_key:
            if current is not None:
                residues.append(current)
            current_key = key
            current = {
                "resname": resname,
                "resid": resid,
                "atoms": {},
                "occupancy": {},
            }

        prev_occ = current["occupancy"].get(atom_name, -1.0)
        if occupancy >= prev_occ:
            current["atoms"][atom_name] = [x, y, z]
            current["occupancy"][atom_name] = occupancy

    if current is not None:
        residues.append(current)
    return residues


def compute_torsion_block(residues):
    num_res = len(residues)
    torsion_features = torch.zeros((num_res, NUM_TORSIONS * 4), dtype=torch.float32)
    torsion_mask = torch.zeros((num_res, NUM_TORSIONS), dtype=torch.bool)
    torsion_angles = torch.full((num_res, NUM_TORSIONS), float("nan"), dtype=torch.float32)

    for i, residue in enumerate(residues):
        atoms = residue["atoms"]

        if i > 0:
            prev_atoms = residues[i - 1]["atoms"]
            if all(name in prev_atoms for name in ["C"]) and all(
                name in atoms for name in ["N", "CA", "C"]
            ):
                phi = compute_dihedral(
                    [prev_atoms["C"], atoms["N"], atoms["CA"], atoms["C"]]
                )
                torsion_angles[i, 0] = phi
                torsion_features[i, 0:4] = torch.tensor(angle_embedding(phi))
                torsion_mask[i, 0] = True

        if i < num_res - 1:
            next_atoms = residues[i + 1]["atoms"]
            if all(name in atoms for name in ["N", "CA", "C"]) and all(
                name in next_atoms for name in ["N"]
            ):
                psi = compute_dihedral(
                    [atoms["N"], atoms["CA"], atoms["C"], next_atoms["N"]]
                )
                torsion_angles[i, 1] = psi
                torsion_features[i, 4:8] = torch.tensor(angle_embedding(psi))
                torsion_mask[i, 1] = True

        resname = residue["resname"]
        for chi_idx in range(1, 5):
            chi_key = f"chi{chi_idx}"
            if resname not in chi_atoms[chi_key]:
                continue
            atom_names = chi_atoms[chi_key][resname][:4]
            if not all(name in atoms for name in atom_names):
                continue
            angle = compute_dihedral([atoms[name] for name in atom_names])
            feat_start = (chi_idx + 1) * 4
            torsion_angles[i, chi_idx + 1] = angle
            torsion_features[i, feat_start : feat_start + 4] = torch.tensor(
                angle_embedding(angle)
            )
            torsion_mask[i, chi_idx + 1] = True

    return torsion_features, torsion_mask, torsion_angles


def preprocess_dataset(zip_path, chain_id, peptide_length, template_path, energy_glob=None):
    _ = extract_atom_order(template_path)

    key_to_col = None
    member_to_energy = None
    if energy_glob is not None:
        key_to_col, member_to_energy = load_energy_map(energy_glob)

    residue_type_ids = []
    position_ids = []
    torsion_features = []
    torsion_masks = []
    energy_rows = []
    skipped = []

    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            if not member.endswith(".pdb"):
                continue

            pdb_text = zf.read(member).decode("utf-8", errors="ignore")
            residues = parse_peptide_chain(pdb_text, chain_id=chain_id)
            if len(residues) != peptide_length:
                continue

            try:
                seq = [res["resname"] for res in residues]
                if not all(resname in AA_TO_ID for resname in seq):
                    raise ValueError("Non-canonical residue found")

                sample_torsion_features, sample_torsion_mask, _ = compute_torsion_block(
                    residues
                )

                residue_type_ids.append(
                    torch.tensor([AA_TO_ID[r] for r in seq], dtype=torch.long)
                )
                position_ids.append(torch.arange(peptide_length, dtype=torch.long))
                torsion_features.append(sample_torsion_features)
                torsion_masks.append(sample_torsion_mask)

                if member_to_energy is not None:
                    if member not in member_to_energy:
                        raise ValueError("Missing energy row for peptide member")
                    energy_rows.append(member_to_energy[member])
            except Exception as exc:
                skipped.append((member, str(exc)))

    result = {
        "residue_type_ids": torch.stack(residue_type_ids),
        "position_ids": torch.stack(position_ids),
        "torsion_features": torch.stack(torsion_features),
        "torsion_mask": torch.stack(torsion_masks),
        "aa_to_id": AA_TO_ID,
        "skipped": skipped,
    }
    if energy_rows:
        result["energy"] = torch.stack(energy_rows)
        result["energy_key_to_col"] = key_to_col
    return result


def write_summary(output_path, dataset):
    summary_path = Path(output_path).with_suffix(".summary.tsv")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("field\tshape_or_value\n")
        f.write(f"residue_type_ids\t{tuple(dataset['residue_type_ids'].shape)}\n")
        f.write(f"position_ids\t{tuple(dataset['position_ids'].shape)}\n")
        f.write(f"torsion_features\t{tuple(dataset['torsion_features'].shape)}\n")
        f.write(f"torsion_mask\t{tuple(dataset['torsion_mask'].shape)}\n")
        if "energy" in dataset:
            f.write(f"energy\t{tuple(dataset['energy'].shape)}\n")
    return summary_path


def write_skipped(output_path, skipped):
    skipped_path = Path(output_path).with_suffix(".skipped.tsv")
    with open(skipped_path, "w", encoding="utf-8") as f:
        f.write("member\terror\n")
        for member, error in skipped:
            f.write(f"{member}\t{error}\n")
    return skipped_path


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess full peptide PDB data into residue-wise torsion tokens."
    )
    parser.add_argument(
        "--zip_path",
        type=str,
        default="dataset/pdb.zip",
        help="Zip archive with peptide PDB files.",
    )
    parser.add_argument(
        "--chain_id",
        type=str,
        default="P",
        help="Peptide chain identifier inside each PDB.",
    )
    parser.add_argument(
        "--peptide_length",
        type=int,
        default=9,
        help="Only keep peptides of this length.",
    )
    parser.add_argument(
        "--template_path",
        type=str,
        default="dataset/template.pdb",
        help="Template PDB used to define per-residue atom order.",
    )
    parser.add_argument(
        "--energy_glob",
        type=str,
        default=None,
        help="Optional glob for full-peptide energy shard files to attach energies.",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="dataset/full_peptides/processed/peptides_len9_tokens.pt",
        help="Output .pt file.",
    )
    args = parser.parse_args()

    dataset = preprocess_dataset(
        zip_path=args.zip_path,
        chain_id=args.chain_id,
        peptide_length=args.peptide_length,
        template_path=args.template_path,
        energy_glob=args.energy_glob,
    )
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dataset, output_path)

    summary_path = write_summary(output_path, dataset)
    skipped_path = write_skipped(output_path, dataset["skipped"])

    print(f"Saved dataset to {output_path}")
    print(f"Saved summary to {summary_path}")
    print(f"Saved skipped log to {skipped_path}")
    print(f"Num samples: {dataset['residue_type_ids'].shape[0]}")
    print(f"Token shape: {tuple(dataset['torsion_features'].shape)}")
    if "energy" in dataset:
        print(f"Energy shape: {tuple(dataset['energy'].shape)}")


if __name__ == "__main__":
    main()
