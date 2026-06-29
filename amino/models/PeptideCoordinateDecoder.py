from math import cos, pi

import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR


class PeptideCoordinateDecoder(nn.Module):
    def __init__(
        self,
        num_residue_types,
        peptide_length,
        torsion_feature_dim,
        torsion_mask_dim,
        max_atoms,
        d_model=256,
        nhead=8,
        num_layers=6,
        dim_feedforward=1024,
        dropout=0.1,
    ):
        super().__init__()
        self.max_atoms = max_atoms
        self.residue_embedding = nn.Embedding(num_residue_types, d_model)
        self.position_embedding = nn.Embedding(peptide_length, d_model)
        self.feature_projection = nn.Sequential(
            nn.Linear(torsion_feature_dim + torsion_mask_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
        )
        self.output_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, max_atoms * 3),
        )

    def forward(self, residue_type_ids, position_ids, torsion_features, torsion_mask):
        continuous = torch.cat((torsion_features, torsion_mask.float()), dim=-1)
        x = self.feature_projection(continuous)
        x = (
            x
            + self.residue_embedding(residue_type_ids)
            + self.position_embedding(position_ids)
        )
        x = self.encoder(x)
        coords = self.output_head(x)
        return coords.view(coords.shape[0], coords.shape[1], self.max_atoms, 3)


def kabsch_align(pred, target):
    pred_mean = pred.mean(dim=0, keepdim=True)
    target_mean = target.mean(dim=0, keepdim=True)
    pred_centered = pred - pred_mean
    target_centered = target - target_mean

    h = pred_centered.transpose(0, 1) @ target_centered
    u, _, vh = torch.linalg.svd(h)
    r = vh.transpose(0, 1) @ u.transpose(0, 1)
    if torch.det(r) < 0:
        vh = vh.clone()
        vh[-1, :] *= -1
        r = vh.transpose(0, 1) @ u.transpose(0, 1)
    aligned = pred_centered @ r + target_mean
    return aligned


class PeptideCoordinateDecoderLightning(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = PeptideCoordinateDecoder(
            num_residue_types=config["num_residue_types"],
            peptide_length=config["peptide_length"],
            torsion_feature_dim=config["torsion_feature_dim"],
            torsion_mask_dim=config["torsion_mask_dim"],
            max_atoms=config["max_atoms"],
            d_model=config["d_model"],
            nhead=config["nhead"],
            num_layers=config["num_layers"],
            dim_feedforward=config["dim_feedforward"],
            dropout=config["dropout"],
        )
        self.lr = config["lr"]
        self.warmup_epochs = max(1, int(config["epochs"] * 0.05))
        self.save_hyperparameters()

    def forward(self, residue_type_ids, position_ids, torsion_features, torsion_mask):
        return self.model(
            residue_type_ids=residue_type_ids,
            position_ids=position_ids,
            torsion_features=torsion_features,
            torsion_mask=torsion_mask,
        )

    def aligned_losses(self, pred, target, atom_mask):
        batch_mse = []
        batch_dist = []
        batch_rmsd = []
        for i in range(pred.shape[0]):
            valid = atom_mask[i].view(-1)
            pred_i = pred[i].view(-1, 3)[valid]
            target_i = target[i].view(-1, 3)[valid]
            aligned_pred = kabsch_align(pred_i, target_i)
            mse = nn.functional.mse_loss(aligned_pred, target_i)
            pred_dist = torch.cdist(aligned_pred, aligned_pred)
            target_dist = torch.cdist(target_i, target_i)
            dist_loss = nn.functional.mse_loss(pred_dist, target_dist)
            rmsd = torch.sqrt(torch.mean((aligned_pred - target_i) ** 2))
            batch_mse.append(mse)
            batch_dist.append(dist_loss)
            batch_rmsd.append(rmsd)
        return (
            torch.stack(batch_mse).mean(),
            torch.stack(batch_dist).mean(),
            torch.stack(batch_rmsd).mean(),
        )

    def shared_step(self, batch, stage):
        pred = self(
            residue_type_ids=batch["residue_type_ids"],
            position_ids=batch["position_ids"],
            torsion_features=batch["torsion_features"],
            torsion_mask=batch["torsion_mask"],
        )
        target = batch["residue_coords"]
        atom_mask = batch["residue_atom_mask"]
        coord_loss, dist_loss, rmsd = self.aligned_losses(pred, target, atom_mask)
        loss = 0.5 * coord_loss + 0.5 * dist_loss
        self.log(f"{stage}_loss", loss, batch_size=pred.shape[0])
        self.log(f"{stage}_coord_loss", coord_loss, batch_size=pred.shape[0])
        self.log(f"{stage}_dist_loss", dist_loss, batch_size=pred.shape[0])
        self.log(f"{stage}_rmsd", rmsd, batch_size=pred.shape[0])
        return loss

    def training_step(self, batch, batch_idx):
        return self.shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self.shared_step(batch, "val")

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.lr,
            weight_decay=self.config["weight_decay"],
        )

        def lr_lambda(epoch):
            if epoch < self.warmup_epochs:
                return float(epoch + 1) / float(self.warmup_epochs)
            progress = (epoch - self.warmup_epochs) / max(
                1, self.trainer.max_epochs - self.warmup_epochs
            )
            return 0.5 * (1.0 + cos(pi * progress))

        scheduler = {
            "scheduler": LambdaLR(optimizer, lr_lambda),
            "interval": "epoch",
            "frequency": 1,
        }
        return [optimizer], [scheduler]
