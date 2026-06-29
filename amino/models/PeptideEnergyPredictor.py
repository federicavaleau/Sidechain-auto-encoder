from math import cos, pi

import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR


class PeptideEnergyPredictor(nn.Module):
    def __init__(
        self,
        num_residue_types,
        peptide_length,
        torsion_feature_dim,
        torsion_mask_dim,
        output_dim,
        d_model=256,
        nhead=8,
        num_layers=6,
        dim_feedforward=1024,
        dropout=0.1,
    ):
        super().__init__()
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
        self.readout = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, output_dim),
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
        pooled = x.mean(dim=1)
        return self.readout(pooled)


class PeptideEnergyPredictorLightning(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = PeptideEnergyPredictor(
            num_residue_types=config["num_residue_types"],
            peptide_length=config["peptide_length"],
            torsion_feature_dim=config["torsion_feature_dim"],
            torsion_mask_dim=config["torsion_mask_dim"],
            output_dim=config["output_dim"],
            d_model=config["d_model"],
            nhead=config["nhead"],
            num_layers=config["num_layers"],
            dim_feedforward=config["dim_feedforward"],
            dropout=config["dropout"],
        )
        self.lr = config["lr"]
        self.warmup_epochs = max(1, int(config["epochs"] * 0.05))
        self.energy_types = config["energy_types"]
        self.register_buffer(
            "energy_mean", torch.as_tensor(config["energy_mean"], dtype=torch.float32)
        )
        self.register_buffer(
            "energy_std", torch.as_tensor(config["energy_std"], dtype=torch.float32)
        )
        self.save_hyperparameters()

    def forward(self, residue_type_ids, position_ids, torsion_features, torsion_mask):
        return self.model(
            residue_type_ids=residue_type_ids,
            position_ids=position_ids,
            torsion_features=torsion_features,
            torsion_mask=torsion_mask,
        )

    def shared_step(self, batch, stage):
        pred = self(
            residue_type_ids=batch["residue_type_ids"],
            position_ids=batch["position_ids"],
            torsion_features=batch["torsion_features"],
            torsion_mask=batch["torsion_mask"],
        )
        target = batch["energy"]
        loss = nn.functional.mse_loss(pred, target)
        self.log(f"{stage}_loss", loss, batch_size=pred.shape[0])

        pred_denorm = pred * self.energy_std + self.energy_mean
        target_denorm = target * self.energy_std + self.energy_mean
        for i, energy_type in enumerate(self.energy_types):
            mae = torch.abs(pred_denorm[:, i] - target_denorm[:, i]).mean()
            self.log(f"{stage}_{energy_type}_mae", mae, batch_size=pred.shape[0])
        total_mae = torch.abs(pred_denorm - target_denorm).mean()
        self.log(f"{stage}_mae", total_mae, batch_size=pred.shape[0])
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
