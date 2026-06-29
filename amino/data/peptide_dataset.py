import torch
from torch.utils.data import Dataset

from amino.data.preprocess_full_peptides import AA_TO_ID, parse_peptide_chain
from amino.utils.utils import extract_residue_type_atom_order


class PeptideTokenDataset(Dataset):
    def __init__(self, data_path):
        data = torch.load(data_path, weights_only=True)
        required_keys = [
            "residue_type_ids",
            "position_ids",
            "torsion_features",
            "torsion_mask",
        ]
        missing = [key for key in required_keys if key not in data]
        if missing:
            raise KeyError(f"Missing required keys in dataset: {missing}")

        self.data = data
        self.residue_type_ids = data["residue_type_ids"].long()
        self.position_ids = data["position_ids"].long()
        self.torsion_features = data["torsion_features"].float()
        self.torsion_mask = data["torsion_mask"].bool()
        self.energy = data["energy"].float() if "energy" in data else None
        self.energy_key_to_col = data.get("energy_key_to_col")
        self.aa_to_id = data.get("aa_to_id", {})
        self.energy_mean = None
        self.energy_std = None

        self.num_samples = self.residue_type_ids.shape[0]
        self.peptide_length = self.residue_type_ids.shape[1]
        self.feature_dim = self.torsion_features.shape[2]
        self.num_torsions = self.torsion_mask.shape[2]
        self.num_residue_types = len(self.aa_to_id) if self.aa_to_id else int(
            self.residue_type_ids.max().item() + 1
        )

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        item = {
            "residue_type_ids": self.residue_type_ids[idx],
            "position_ids": self.position_ids[idx],
            "torsion_features": self.torsion_features[idx],
            "torsion_mask": self.torsion_mask[idx],
        }
        if self.energy is not None:
            item["energy"] = self.energy[idx]
        return item

    def normalize_energy(self, mean=None, std=None):
        if self.energy is None:
            raise ValueError("Dataset does not contain energy targets")
        if mean is None:
            mean = self.energy.mean(dim=0)
        if std is None:
            std = self.energy.std(dim=0)
        std = torch.clamp(std, min=1e-8)
        self.energy = (self.energy - mean) / std
        self.energy_mean = mean
        self.energy_std = std
        return mean, std


class PeptideStructureDataset(PeptideTokenDataset):
    def __init__(self, data_path, zip_path, template_path, chain_id="P"):
        super().__init__(data_path)
        self.zip_path = zip_path
        self.template_path = template_path
        self.chain_id = chain_id
        self.atom_order_map = extract_residue_type_atom_order(template_path)
        self.max_atoms = max(len(self.atom_order_map[aa]) for aa in self.atom_order_map)
        self.residue_coords, self.residue_atom_mask = self._load_structure_targets()

    def _build_member_order(self):
        import zipfile

        members = []
        with zipfile.ZipFile(self.zip_path) as zf:
            for member in zf.namelist():
                if not member.endswith(".pdb"):
                    continue
                pdb_text = zf.read(member).decode("utf-8", errors="ignore")
                residues = parse_peptide_chain(pdb_text, chain_id=self.chain_id)
                if len(residues) != self.peptide_length:
                    continue
                seq = [res["resname"] for res in residues]
                if not all(resname in AA_TO_ID for resname in seq):
                    continue
                members.append((member, residues))
        return members

    def _load_structure_targets(self):
        if "residue_coords" in self.data and "residue_atom_mask" in self.data:
            coords = self.data["residue_coords"].float()
            atom_mask = self.data["residue_atom_mask"].bool()
            if coords.shape[0] != self.num_samples:
                raise ValueError(
                    f"Stored coordinate count mismatch: tokens={self.num_samples}, coords={coords.shape[0]}"
                )
            return coords, atom_mask

        members = self._build_member_order()
        if len(members) != self.num_samples:
            raise ValueError(
                f"Token/structure count mismatch: tokens={self.num_samples}, structures={len(members)}"
            )

        coords = torch.zeros(
            (self.num_samples, self.peptide_length, self.max_atoms, 3),
            dtype=torch.float32,
        )
        atom_mask = torch.zeros(
            (self.num_samples, self.peptide_length, self.max_atoms),
            dtype=torch.bool,
        )

        inv_aa = {idx: aa for aa, idx in self.aa_to_id.items()}
        for sample_idx, (_, residues) in enumerate(members):
            expected_ids = self.residue_type_ids[sample_idx].tolist()
            for res_idx, residue in enumerate(residues):
                expected_name = inv_aa[expected_ids[res_idx]]
                if residue["resname"] != expected_name:
                    raise ValueError(
                        f"Residue order mismatch at sample {sample_idx}, residue {res_idx}: "
                        f"{residue['resname']} != {expected_name}"
                    )
                atom_order = self.atom_order_map[residue["resname"]]
                for atom_idx, atom_name in enumerate(atom_order):
                    if atom_name not in residue["atoms"]:
                        raise ValueError(
                            f"Missing atom {atom_name} in sample {sample_idx}, residue {res_idx}"
                        )
                    coords[sample_idx, res_idx, atom_idx] = torch.tensor(
                        residue["atoms"][atom_name], dtype=torch.float32
                    )
                    atom_mask[sample_idx, res_idx, atom_idx] = True
        return coords, atom_mask

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        item["residue_coords"] = self.residue_coords[idx]
        item["residue_atom_mask"] = self.residue_atom_mask[idx]
        return item
