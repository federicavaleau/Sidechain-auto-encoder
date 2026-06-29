import argparse

import torch

from amino.data.datasets import (
    LatentEvalDataset,
    SidechainDataset,
    iqr_filtering_energy,
    normalizing_energy,
)
from amino.utils.utils import create_clean_path, write_pdb

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--aminos", nargs="+", default=["ARG", "LYS", "MET"])
    parser.add_argument("--modes", nargs="+", default=["full", "synth/high_energy"])
    parser.add_argument("--lrs", nargs="+", type=float, default=[10, 1])
    parser.add_argument("--eval-root", default="eval")
    parser.add_argument("--models", nargs="+", default=["HAE", "torsion", "mapping"])
    return parser.parse_args()


args = parse_args()
top_k = args.top_k
aminos = args.aminos
forces = ["PeriodicTorsionForce", "LJForce", "CoulombForce"]
modes = args.modes
lrs = args.lrs
eval_path = args.eval_root
models = args.models
for amino in aminos:
    for mode in modes:
        print(amino, mode)
        dataset_root = f"dataset/{mode}"
        mode_label = mode.replace("/", "_")
        dataset = LatentEvalDataset(
            amino,
            f"{dataset_root}/data",
            f"{dataset_root}/torsion_latents_dim1",
            f"{dataset_root}/energy",
            force_types=forces,
            iqr_filter_energy=True,
            normalize_energy=True,
            fixed_O=True,
            inf_filter=True,
        )
        norm_energy = dataset.energy
        original_energy = dataset.energy * dataset.std + dataset.mean
        val, idxs = torch.topk(
            original_energy.sum(dim=1), k=5, largest=False, sorted=True
        )
        store_path = f"pdbs/low_energy/{amino}/{mode}"
        #create_clean_path(store_path)
        for i, idx in enumerate(idxs):
            struct = dataset.sidechain_positions[idx]
            struct_energy = original_energy[idx]
            f_name = f"data_{mode_label}_"
            # for energy, norm_energy in zip(struct_energy, dataset.energy[idx]):
            #     f_name += f"{energy:.2f}_^{norm_energy:.2f}^_"
            f_name += f"{i}_{struct_energy.sum():.2f}_^{norm_energy[idx].sum():.2f}^"
            write_pdb(amino, dataset.atom_order, struct, f"{store_path}/{f_name}.pdb")

        data_key_to_col, data_energy = torch.load(
            f"dataset/{mode}/energy/{amino}.pt", weights_only=True
        )
        data_energy = iqr_filtering_energy(data_energy)
        cols = []
        for i, name in enumerate(forces):
            col = data_key_to_col[name]
            cols.append(col)
        data_energy = data_energy[:, cols]
        _, data_mean, data_std = normalizing_energy(data_energy)
        # For each LR
        for model in models:
            path = f"{eval_path}/{mode}/{model}/{amino}"
            for lr in lrs:
                try:
                    new_key_to_col, all_energy, pred_energy, clash_metric = torch.load(
                        f"{path}/{lr}/energy_results.pt"
                    )
                    samples = torch.load(f"{path}/{lr}/{amino}.pt")
                    norm_energy = (all_energy - data_mean) / data_std
                    original_energy = all_energy
                    val, idxs = torch.topk(
                        original_energy.sum(dim=1),
                        k=min(top_k, all_energy.shape[0]),
                        largest=False,
                        sorted=True,
                    )
                    for i, idx in enumerate(idxs):
                        struct = samples[idx]
                        f_name = f"sample_{mode_label}_model_{model}_lr_{lr}_"
                        # for energy, norm_energy in zip(
                        #     all_energy[idx], norm_all_energy[idx]
                        # ):
                        #     f_name += f"{energy:.2f}_^{norm_energy:.2f}^_"
                        f_name += f"{i}_{all_energy[idx].sum():.2f}_^{pred_energy[idx].sum():.2f}^"
                        write_pdb(
                            amino,
                            dataset.atom_order,
                            struct,
                            f"{store_path}/{f_name}.pdb",
                        )
                except FileNotFoundError as e:
                    print("File not found", e)
