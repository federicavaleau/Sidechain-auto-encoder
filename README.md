# Learning Molecular Energy Landscapes for Energy Guided Protein Conformation Sampling

This repository contains code for energy-guided sampling of amino-acid side chains, peptide backbones, and full length-9 peptides. The project compares torsion, hybrid, and hyperspherical autoencoder representations for side-chain sampling, then extends the torsion-token representation to transformer-based full-peptide models.


## Repository layout

```text
amino/
  data/        Dataset preprocessing and synthetic-data generation
  energy/      OpenMM energy calculation utilities
  models/      Side-chain, backbone, and full-peptide models
  sampling/    Energy-guided sampling and sample selection
  visualize/   Figure-generation scripts

configs/
  full/        Side-chain models trained on PDB-derived data
  synth/       Side-chain models trained on synthetic/high-energy data
  backbone.yaml

jobfiles/
  dataset/     Dataset preprocessing jobs
  energy/      OpenMM energy calculation jobs
  full/        PDB side-chain training jobs
  synth/       Synthetic side-chain training jobs
  peptide/     Backbone training/sampling jobs
  *.job        Full-peptide transformer, CV, sampling, and initialization jobs
```

## Installation

First, clone this repository, then run the following commands. A Snellius
installation job file can be found in jobfiles/install_env.job.

Create a new conda environment:

```bash
conda create --yes --name sidechain python=3.10 numpy matplotlib
conda activate sidechain
conda install wandb scikit-learn plotly openmm pandas seaborn --channel conda-forge
pip install typing_extensions
pip install -e .
```

Install PyTorch with CUDA support:

```bash
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

Install PyTorch Lightning:

```bash
conda install lightning -c conda-forge
```

Install Torch KD-Tree:

```bash
git clone https://github.com/thomgrand/torch_kdtree
cd torch_kdtree
git submodule init
git submodule update
pip install .
```

Instructions for compiling extra dimensions can be found in the
[Torch KD-Tree repository](https://github.com/thomgrand/torch_kdtree).

Install PDB fixer:

```bash
git clone https://github.com/openmm/pdbfixer.git
cd pdbfixer/
python setup.py install
```

## 1. Side-chain experiments

These experiments compare side-chain representations on PDB-derived and synthetic datasets:

- torsion model
- hybrid/mapping model
- hyperspherical autoencoder variants

### Dataset processing

The preprocessed dataset should be placed in `dataset/`. First download the
dataset from Zenodo:

```text
https://zenodo.org/records/16752382?token=eyJhbGciOiJIUzUxMiJ9.eyJpZCI6ImQxYjU2YWFiLTkwYjAtNDMzMi1hMzY3LThhMTliNmVlNTYzOCIsImRhdGEiOnt9LCJyYW5kb20iOiI1NWMxZDE4M2U4ZGJkYTkyODU1ZjFjODk0OGFlOGM4YSJ9.XrKTJIJoXhWWdV499T1v1D-Xax5I_sesEPqcJleJGNcHHbL-pMIfKTgi64iDTh_tG0Sy8GnQjyaoB9TY6IpLUg
```

After download, place the archive at the repository root and extract it so that
the following paths exist:

```text
dataset/full/data/ARG.pt
dataset/full/data/LYS.pt
dataset/full/data/MET.pt
```

The synthetic side-chain dataset can be generated from the PDB-derived
side-chain tensors using:

```bash
sbatch jobfiles/dataset/sidechain_synth.job
```

This writes synthetic side-chain conformations and torsion latent files under:

```text
dataset/synth/data/
dataset/synth/torsion_latents_dim1/
dataset/synth/torsion_latents_dim2/
```

OpenMM energies are then calculated separately for the PDB-derived and
synthetic side-chain datasets.

PDB-derived side-chain energy calculation:

```bash
sbatch --array=0-2 jobfiles/energy/sidechain_pdb_energy.job
```

This runs `amino/clustering/kmeans.py`, selects representative PDB-derived
side-chain conformations in torsion space, calculates OpenMM energy terms, and
writes:

```text
dataset/full/energy/<AMINO>.pt
dataset/full/torsion_latents_dim1/<AMINO>.pt
dataset/full/torsion_latents_dim2/<AMINO>.pt
```

Synthetic side-chain energy calculation:

```bash
sbatch --array=0-2 jobfiles/energy/sidechain_synth_energy.job
```

This runs `amino/energy/struct_to_energy_multi.py` and writes:

```text
dataset/synth/energy/<AMINO>.pt
```

The filtered/high-energy synthetic datasets used for synthetic-model training
can be generated selecting the cutoff percentile:

```bash
python amino/data/high_energy_synth_data.py --percentile 90
```

or, on Snellius:

```bash
sbatch jobfiles/dataset/sidechain_filter_synth.job
```

This writes filtered synthetic datasets such as:

```text
dataset/synth/high_energy_50/
dataset/synth/high_energy_70/
dataset/synth/high_energy_90/
```


### Training

For training the different models on PDB dataset run:

```bash
sbatch --array=0-2 jobfiles/full/HAE.job
sbatch --array=0-2 jobfiles/full/HAE_no_uni.job
sbatch --array=0-2 jobfiles/full/HAE_decoder.job
sbatch --array=0-2 jobfiles/full/HAE_decoder_energy.job
sbatch --array=0-2 jobfiles/full/HAE_energy_predictor.job
sbatch --array=0-2 jobfiles/full/torsion_decoder.job
sbatch --array=0-2 jobfiles/full/torsion_energy_predictor_dim1.job
sbatch --array=0-2 jobfiles/full/torsion_energy_predictor_dim2.job
sbatch --array=0-2 jobfiles/full/mapping/mapping.job
```

For synthetic side-chain dataset:

```bash
sbatch --array=0-2 jobfiles/synth/HAE.job
sbatch --array=0-2 jobfiles/synth/HAE_no_uni.job
sbatch --array=0-2 jobfiles/synth/HAE_decoder.job
sbatch --array=0-2 jobfiles/synth/HAE_decoder_energy.job
sbatch --array=0-2 jobfiles/synth/HAE_energy_predictor.job
sbatch --array=0-2 jobfiles/synth/torsion_decoder.job
sbatch --array=0-2 jobfiles/synth/torsion_energy_predictor_dim1.job
sbatch --array=0-2 jobfiles/synth/torsion_energy_predictor_dim2.job
sbatch --array=0-2 jobfiles/synth/mapping/mapping.job
```

The `HAE_decoder`, `HAE_decoder_energy`, and `HAE_energy_predictor` jobs are
second-stage HAE jobs. They require precomputed `HAE_latents` for the matching
dataset, for example `dataset/full/HAE_latents/` or
`dataset/synth/high_energy_90/HAE_latents/`. The torsion and mapping jobs do
not require these HAE latent files.

### Sampling and evaluation


Representative jobs:

```bash
sbatch jobfiles/sample_lowenergy.job
```

This runs `amino/sampling/evaluate_energy.py` for the torsion and hybrid models
on the PDB-derived dataset and the `dataset/synth/high_energy_90` filtered
synthetic dataset, then calls
`amino/sampling/get_lowest_energy_struct.py` to export the lowest-energy sampled
structures.


## 2. Backbone experiments

Backbone experiments use `GLY` as a backbone-only peptide representation. Each
peptide residue is represented using only the backbone atoms `N`, `CA`, `C`, and
`O`.

### Dataset processing

The backbone workflow uses the same downloaded PDB archive described in the
side-chain section. After extracting the dataset, the raw PDB files should be
available under:

```text
dataset/pdb/
```

The backbone preprocessing step extracts chain `P` from each PDB file, keeps
only backbone atoms, groups peptides by length, and writes length-specific
tensors. For the length-9 backbone experiments, run:

```bash
sbatch jobfiles/dataset/backbone_len9_preprocess.job
```

This creates:

```text
dataset/backbone_tensors/peptides_len9.pt
dataset/backbone_tensors/peptides_len9.txt
dataset/backbone_len9/data/GLY.pt
dataset/backbone_len9/data/GLY_sequences.txt
```

OpenMM energies for the length-9 backbone tensors are calculated with:

```bash
sbatch jobfiles/energy/peptides_len9_energy.job
```

This writes:

```text
dataset/backbone_len9/energy/GLY.pt
```

Finally, generate the torsion latent representations used by the torsion
decoder and torsion energy predictor:

```bash
sbatch jobfiles/peptide/latent_dim.job
```

This writes:

```text
dataset/backbone_len9/torsion_latents_dim1/GLY.pt
dataset/backbone_len9/torsion_latents_dim2/GLY.pt
```

After these steps, the expected training layout is:

```text
dataset/backbone_len9/
  data/GLY.pt
  energy/GLY.pt
  torsion_latents_dim1/GLY.pt
  torsion_latents_dim2/GLY.pt
```


Relevant config:

```text
configs/backbone.yaml
```

Training jobs:

```bash
sbatch jobfiles/peptide/torsion_decoder.job
sbatch jobfiles/peptide/torsion_energy_predictor_dim1.job
sbatch jobfiles/peptide/torsion_energy_predictor_dim2.job
sbatch jobfiles/peptide/mapping.job
```

Sampling jobs:

```bash
sbatch jobfiles/peptide/sample_lowenergy.job
sbatch jobfiles/peptide/sample_lowenergy_torsion.job
```

## 3. Full-peptide experiments

The full-peptide model represents each residue as a torsion token containing periodic torsion features, a torsion-validity mask, residue identity, and position embedding.

Main models:

```text
amino/models/PeptideEnergyPredictor.py      Predicts peptide-level LJ, Coulomb, torsion terms
amino/models/PeptideCoordinateDecoder.py    Coordinate regressor used to decode torsion-token features
```

### Dataset processing

Generate full-peptide torsion tokens:

```bash
sbatch jobfiles/dataset/full_peptide_preprocess.job
```

Calculate PDB full-peptide OpenMM energies:

```bash
sbatch --array=0-2 jobfiles/energy/full_peptide_len9_energy.job
```

Generate synthetic full-peptide conformations:

```bash
sbatch jobfiles/dataset/full_peptide_synth.job
```

Calculate synthetic full-peptide energies:

```bash
sbatch --array=0-5 jobfiles/energy/synth_full_peptide_len9_energy.job
```

Filter synthetic full peptides by PDB-energy percentile and LJ/IQR criteria:

```bash
sbatch jobfiles/dataset/high_energy_synth_full_peptides.job
python amino/data/filter_full_peptides_by_lj.py
```

### Training

Single-run full-peptide models:

```bash
sbatch jobfiles/full_peptide_energy_predictor.job
sbatch jobfiles/full_peptide_decoder.job
```

Cross-validation training:

```bash
sbatch --array=0-19 jobfiles/full_peptide_cv.job
```
### Sampling

Best cross-validation model sampling over learning-rate/step grids:

```bash
sbatch --array=0-17%4 jobfiles/full_peptide_sampling_cv_best.job
```

Sampling with perturbed initialization:

```bash
sbatch --array=0-1 jobfiles/perturbed_peptides.job
```

Sampling from straight GLY9 initialization with optional clash penalty grids:

```bash
sbatch --array=0-71%8 jobfiles/straight_gly9_clash_grid.job
```

Timing-only sampling:

```bash
sbatch jobfiles/full_peptide_sampling_timing.job
```

The sampler supports:

```text
--init_mode dataset   Use dataset torsions
--init_mode random    Random torsions
--init_mode single    Single initialization dataset, e.g. straight GLY9
--clash_weight        Optional differentiable non-bonded clash penalty
--clash_frequency     Frequency for applying the clash penalty
--clash_cutoff        Non-bonded clash cutoff
--clash_tau           Smoothness parameter for the clash penalty
```

## 4. Figures

The main thesis figures can be regenerated after the corresponding datasets,
training outputs, sampling outputs, and evaluation files have been created.
All commands should be run from the repository root.

Side-chain synthetic realism RMSD grid:

```bash
python amino/visualize/plot_realism_rmsd_grid.py \
  --results_root results/synth \
  --output_path figures/SynthRealism_RMSD_Grid_LargeFont_SharedY.pdf
```

Side-chain recall curves for the best sampled models:

```bash
python results/visualize/figures/recall_plot.py
```

This writes:

```text
figures/BestModels_RecallAtK_AminoColors.pdf
```

Full-peptide initial-to-final RMSD heatmaps:

```bash
python amino/visualize/plot_initial_final_rmsd_heatmaps.py \
  --sample_root pdbs/low_energy/full_peptide_cv_best_sampling \
  --figure_output figures/FullPeptide_InitialFinal_RMSD_Heatmaps.pdf \
  --table_output figures/FullPeptide_InitialFinal_RMSD_Statistics.tsv
```

Backbone energy distributions:

```bash
python amino/visualize/plot_peptide_energy_four_panel.py \
  --energy_patterns dataset/backbone_len9/energy/GLY.pt \
  --labels "Backbone PDB" \
  --title "Length-9 Backbone Energy Distributions" \
  --output_path figures/Backbone_Energy_Distributions_FourPanel.pdf
```

Full-peptide PDB and synthetic energy distributions:

```bash
python amino/visualize/plot_peptide_energy_four_panel.py \
  --energy_patterns \
    "dataset/full_peptides/energy/peptides_len9_shard*.pt" \
    "dataset/synth/full_peptides/energy/peptides_len9_synth_200k_shard*.pt" \
  --labels "PDB" "Synthetic" \
  --title "Full-Peptide Energy Distributions" \
  --output_path figures/FullPeptide_PDB_Synthetic_Energy_Distributions_FourPanel.pdf
```

Predicted versus OpenMM energy for the best full-peptide CV models, together
with the energy-term learning-rate grid:

```bash
python amino/visualize/plot_best_cv_predicted_vs_openmm.py \
  --sample_root pdbs/low_energy/full_peptide_cv_best_sampling \
  --combined_output figures/BestCVModels_Predicted_vs_OpenMM_Energy_FullRange.pdf \
  --grid_output figures/BestCVModels_EnergyTerms_LearningRates_Grid_FullRange.pdf \
  --full_range
```

Recall of generated full-peptide conformations:

```bash
python amino/visualize/plot_generated_recall_at_fixed_topk.py \
  --generated_pdb_root pdbs/low_energy/full_peptide_cv_best_sampling/pdb/lr0.001_steps200 \
  --generated_synth_root pdbs/low_energy/full_peptide_cv_best_sampling/synth_lj1000_iqr/lr0.001_steps200 \
  --output_path figures/BestCVModels_GeneratedPeptides_RecallTop10Top50.pdf \
  --output_tsv figures/BestCVModels_GeneratedPeptides_RecallTop10Top50.tsv
```

Cumulative mean energy of the top-100 full-peptide conformations:

```bash
python amino/visualize/plot_topk_mean_energy_with_generated.py \
  --output_path figures/Peptide_Top100_CumulativeMeanEnergy_BestGenerated.pdf \
  --output_tsv figures/Peptide_Top100_CumulativeMeanEnergy_BestGenerated.tsv
```

## Credits

The side-chain implementation in this repository is modified from
[X-lab-3D/Sidechain-auto-encoder](https://github.com/X-lab-3D/Sidechain-auto-encoder).
