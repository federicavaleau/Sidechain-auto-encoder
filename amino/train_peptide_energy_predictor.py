import argparse
import os
import sys
from datetime import datetime

import pytorch_lightning as pl
import torch
import yaml
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from sklearn.model_selection import KFold, train_test_split
from torch.utils.data import DataLoader, Subset

import wandb
from amino.data.peptide_dataset import PeptideTokenDataset
from amino.data.preprocess_full_peptides import AA_TO_ID, load_energy_map, parse_peptide_chain
from amino.models.PeptideEnergyPredictor import PeptideEnergyPredictorLightning


def load_config(args):
    config = {
        key: value
        for key, value in vars(args).items()
        if key != "config_file" and value is not None
    }
    if args.config_file:
        with open(args.config_file, "r", encoding="utf-8") as file:
            yaml_config = yaml.safe_load(file) or {}
            config = {**config, **yaml_config}
    return config


def build_member_order(zip_path, chain_id, peptide_length):
    import zipfile

    members = []
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            if not member.endswith(".pdb"):
                continue
            pdb_text = zf.read(member).decode("utf-8", errors="ignore")
            residues = parse_peptide_chain(pdb_text, chain_id=chain_id)
            if len(residues) != peptide_length:
                continue
            seq = [res["resname"] for res in residues]
            if not all(resname in AA_TO_ID for resname in seq):
                continue
            members.append(member)
    return members


def main(config):
    dataset = PeptideTokenDataset(config["data_path"])
    if dataset.energy is None:
        if config.get("energy_path"):
            key_to_col, energy = torch.load(
                config["energy_path"], map_location="cpu", weights_only=True
            )
            if energy.shape[0] != len(dataset):
                raise ValueError(
                    f"Energy/data length mismatch: dataset has {len(dataset)} samples "
                    f"but energy file has {energy.shape[0]} rows."
                )
            dataset.energy = energy.float()
            dataset.energy_key_to_col = key_to_col
        elif not config.get("energy_glob"):
            raise ValueError(
                "The processed peptide dataset does not contain energy labels. "
                "Pass --energy_path or --energy_glob to load calculated energies."
            )
        else:
            key_to_col, member_to_energy = load_energy_map(config["energy_glob"])
            members = build_member_order(
                zip_path=config["zip_path"],
                chain_id=config["chain_id"],
                peptide_length=config["peptide_length"],
            )
            ordered_members = [member for member in members if member in member_to_energy]
            if len(ordered_members) != len(dataset):
                raise ValueError(
                    f"Energy/member alignment mismatch: dataset has {len(dataset)} samples "
                    f"but matched {len(ordered_members)} energy rows from the shard files."
                )
            dataset.energy = torch.stack([member_to_energy[member] for member in ordered_members])
            dataset.energy_key_to_col = key_to_col
    if dataset.energy_key_to_col is None:
        raise ValueError(
            "Energy labels were loaded but energy_key_to_col is still missing."
        )

    requested_terms = config["energy_terms"]
    missing_terms = [term for term in requested_terms if term not in dataset.energy_key_to_col]
    if missing_terms:
        raise KeyError(f"Requested energy terms not found in dataset: {missing_terms}")

    energy_cols = [dataset.energy_key_to_col[term] for term in requested_terms]
    dataset.energy = dataset.energy[:, energy_cols]
    dataset.energy_key_to_col = {
        term: idx for idx, term in enumerate(requested_terms)
    }

    indices = list(range(len(dataset)))
    if config.get("num_folds", 1) > 1:
        kfold = KFold(
            n_splits=config["num_folds"],
            shuffle=True,
            random_state=config["seed"],
        )
        folds = list(kfold.split(indices))
        fold_index = config["fold_index"]
        if fold_index < 0 or fold_index >= config["num_folds"]:
            raise ValueError(
                f"fold_index must be in [0, {config['num_folds'] - 1}], got {fold_index}"
            )
        train_idx, val_idx = folds[fold_index]
        train_idx, val_idx = train_idx.tolist(), val_idx.tolist()
    else:
        train_idx, val_idx = train_test_split(
            indices,
            test_size=config["val_ratio"],
            random_state=config["seed"],
            shuffle=True,
        )

    train_energy = dataset.energy[train_idx]
    energy_mean = train_energy.mean(dim=0)
    energy_std = torch.clamp(train_energy.std(dim=0), min=1e-8)
    dataset.normalize_energy(mean=energy_mean, std=energy_std)

    config["num_residue_types"] = dataset.num_residue_types
    config["peptide_length"] = dataset.peptide_length
    config["torsion_feature_dim"] = dataset.feature_dim
    config["torsion_mask_dim"] = dataset.num_torsions
    config["output_dim"] = dataset.energy.shape[1]
    config["energy_mean"] = energy_mean
    config["energy_std"] = energy_std
    config["energy_types"] = requested_terms

    train_dataset = Subset(dataset, train_idx)
    val_dataset = Subset(dataset, val_idx)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=config["num_workers"],
        persistent_workers=True if config["num_workers"] > 0 else False,
        pin_memory=False if sys.platform.startswith("win") else True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=config["num_workers"],
        persistent_workers=True if config["num_workers"] > 0 else False,
        pin_memory=False if sys.platform.startswith("win") else True,
    )

    unique_id = datetime.now().strftime("%Y%m%d%H%M%S%f")
    config["id"] = unique_id
    run_name = config.get("name") or f"peptide_energy_{unique_id}"
    if config.get("num_folds", 1) > 1:
        run_name = f"{run_name}_fold{config['fold_index'] + 1}of{config['num_folds']}"
    project_name = config.get("project", "Peptide energy predictor")
    group_name = config.get("group")

    model = PeptideEnergyPredictorLightning(config)
    wandb_logger = WandbLogger(
        name=run_name,
        project=project_name,
        group=group_name,
    )
    wandb_logger.experiment.config.update(config)

    checkpoint_callback = ModelCheckpoint(
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        dirpath=f"checkpoints/full_peptides/energy_predictor/{unique_id}",
        filename="best_{epoch}-{val_loss:.4f}",
    )
    lr_monitor = LearningRateMonitor(logging_interval="epoch")

    trainer = pl.Trainer(
        logger=wandb_logger,
        max_epochs=config["epochs"],
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        callbacks=[checkpoint_callback, lr_monitor],
        log_every_n_steps=10,
    )

    torch.set_float32_matmul_precision("high")
    torch.compile(model, mode="reduce-overhead")
    trainer.fit(model, train_loader, val_loader)
    wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train a peptide transformer energy predictor on residue-wise torsion tokens."
    )
    parser.add_argument("--config_file", type=str, default=None)
    parser.add_argument("--project", type=str, default="Peptide energy predictor")
    parser.add_argument("--group", type=str, default=None)
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument(
        "--data_path",
        type=str,
        default="dataset/full_peptides/processed/peptides_len9_tokens.pt",
    )
    parser.add_argument("--zip_path", type=str, default="dataset/pdb.zip")
    parser.add_argument("--chain_id", type=str, default="P")
    parser.add_argument("--peptide_length", type=int, default=9)
    parser.add_argument(
        "--energy_glob",
        type=str,
        default="dataset/full_peptides/energy/peptides_len9_shard*.pt",
    )
    parser.add_argument("--energy_path", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--num_folds", type=int, default=1)
    parser.add_argument("--fold_index", type=int, default=0)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--num_layers", type=int, default=6)
    parser.add_argument("--dim_feedforward", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument(
        "--energy_terms",
        nargs="+",
        default=["LJForce", "CoulombForce", "PeriodicTorsionForce"],
    )
    args = parser.parse_args()

    config = load_config(args)
    os.makedirs("checkpoints/full_peptides/energy_predictor", exist_ok=True)
    main(config)
