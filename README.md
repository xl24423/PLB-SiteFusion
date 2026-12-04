# PLB-SiteFusion

Official implementation of the **AAAI 2027** paper:

**PLB-SiteFusion: Protein--Ligand Binding Site Prediction via Complementary Model Variant Fusion**  
Yajie Meng, Lei Xiong, Shuting Jin, Xianfang Tang, Zilong Zhang, Feifei Cui, Lihong Peng, Qiangguo Jin, Bing Wang\*, Peng Wang\*, Junlin Xu\*

## Overview

PLB-SiteFusion augments ligand-aware residue-graph--ligand interaction modeling with four complementary residue-level signals: docking geometry (6D), atom-type interaction chemistry (72D), ion coordination (18D), and MSA evolutionary conservation (8D). It trains four complementary variants (`fullpose`, `fullpose_iondrop010`, `posechem`, `posechem_iondrop010`) with differentiated docking-geometry access and training-time ion-coordination dropout, and combines their residue probability predictions via validation-guided weighted fusion.

> **Note:** Public benchmark datasets, trained checkpoints, pretrained protein/molecule encoders, and large feature caches are not bundled directly in this repository due to file-size limits. Pretrained encoders can be downloaded automatically via `python -m plb_sitefusion.download_weights`.

## Repository Layout

```text
PLB-SiteFusion/
├── plb_sitefusion/
│   ├── config.py             # Dataset paths, hyperparameters, and 4-variant presets
│   ├── model.py              # PLBSiteFusion graph transformer architecture & Noam optimizer
│   ├── dataset.py            # Unified BindingDataset / InferenceDataset & feature loaders
│   ├── train.py              # Single-variant training (BCE + EMA + consistency + IonDrop)
│   ├── evaluate.py           # Residue-level evaluation on validation / test splits
│   ├── ensemble.py           # Validation weight sweep, test fusion, and summary metrics
│   ├── predict.py            # Four-variant inference on new protein--ligand inputs
│   ├── features_pose.py      # Docking geometry (5D) + interaction chemistry (72D) + optional Vina docking
│   ├── features_msa.py       # MMseqs2 A3M splitting & 8D MSA conservation features
│   └── download_weights.py   # Hugging Face downloader for Ankh-large & MolFormer-XL
├── configs/four_variants.json
├── notebooks/reproduce_plb_sitefusion.ipynb
├── example/                  # Example PDBs, sequences, and ligand SMILES
├── tools/                    # Normalization statistics, ligand dictionaries, mkdssp, msms
├── environment.yml
├── requirements.txt
├── INSTALL.md
└── LICENSE
```

## Installation

See [`INSTALL.md`](INSTALL.md) for details. Recommended Conda setup:

```bash
conda env create -f environment.yml
conda activate PLB-SiteFusion
```

Download pretrained encoders (Ankh-large and MolFormer-XL):

```bash
python -m plb_sitefusion.download_weights -o tools
# Optional mirror in China:
# HF_MIRROR=https://hf-mirror.com/ python -m plb_sitefusion.download_weights -o tools
```

## Datasets and Expected Layout

All three benchmarks used in the paper are publicly available from their original releases (based on BioLiP / BioLiP2):

- **DS1 (`LigBind`)**: 19 common ligand classes from [LigBind](https://github.com/YYingXia/LigBind) (7,295 / 828 / 2,841 train / validation / test pairs after removing 157 training samples with sequences identical to validation).
- **DS2 (`GPSite`)**: 4 metal ions (`CA`, `MG`, `MN`, `ZN`) and 2 polyatomic ligands (`ATP`, `HEM`) from [GPSite](https://github.com/biomed-AI/GPSite) (5,395 / 603 / 806 pairs).
- **DS3 (`Unseen`)**: unseen-ligand benchmark from [LABind](https://github.com/ljquanlab/LABind) (29,412 / 6,339 / 1,087 pairs across 478 unseen test ligand classes; 4 / 49 / 5 unparseable or missing-input pairs excluded).

Set `PLB_SITEFUSION_ROOT` (or `DATA_ROOT` in the notebook) to a directory structured as:

```text
DATA_ROOT/
  Unseen/   # or LigBind / GPSite (or any custom dataset split)
    label/train/train.fa
    label/validation/validation.fa
    label/test/*.fa
    source_pdb/*.pdb
    source_dssp/*.npy
    source_pos/*.npy
    ankh/*.npy
    pose/{train,valid,test}/<sample>/<sample>_posefeat.npz
    conservation_reweight/{train,valid,test}/<sample>/<sample>_consfeat.npz
  Output/
```

## Usage

### 1. Feature Extraction

See Section 1 of [`notebooks/reproduce_plb_sitefusion.ipynb`](notebooks/reproduce_plb_sitefusion.ipynb) to extract all base features (DSSP, MSMS 3D coordinates, Ankh, MolFormer).

Generate unified 5D docking geometry + 72D interaction chemistry `.npz` sidecars from docked `*_out.pdbqt` poses (add `--run_vina` to run blind AutoDock Vina first):

```bash
python -m plb_sitefusion.features_pose \
  --pose_root /path/to/DATA_ROOT/Unseen/pose \
  --pdb_dir /path/to/DATA_ROOT/Unseen/source_pdb
```

Generate 8D MSA conservation `.npz` features from MMseqs2 A3M files:

```bash
python -m plb_sitefusion.features_msa \
  --train_file /path/to/DATA_ROOT/Unseen/label/train/train.fa \
  --valid_file /path/to/DATA_ROOT/Unseen/label/validation/validation.fa \
  --msa_dir /path/to/DATA_ROOT/Unseen/msa \
  --out_root /path/to/DATA_ROOT/Unseen/conservation_reweight
```

> 18D ion-coordination features are computed automatically on the fly in `plb_sitefusion/dataset.py`.

### 2. Train Each of the Four Variants

Set `PLB_SITEFUSION_EXPERIMENT` to each of `fullpose`, `fullpose_iondrop010`, `posechem`, `posechem_iondrop010`:

```bash
export PLB_SITEFUSION_ROOT=/path/to/DATA_ROOT
export PLB_SITEFUSION_DATASET=Unseen
export PLB_SITEFUSION_EXPERIMENT=fullpose_iondrop010
python -m plb_sitefusion.train
```

### 3. Evaluate Trained Variants

```bash
python -m plb_sitefusion.evaluate --split validation
python -m plb_sitefusion.evaluate --split test
```

### 4. Validation-Guided Variant Fusion

Select nonnegative fusion weights on validation predictions (`step=0.05`, objective: validation G-AUPR) and apply them to test predictions:

```bash
python -m plb_sitefusion.ensemble sweep \
  --pred fullpose=$PLB_SITEFUSION_ROOT/Output/Unseen_ens_fullpose_pat5/diagnostics/validation_latest/residue_predictions.csv.gz \
         fullpose_iondrop010=$PLB_SITEFUSION_ROOT/Output/Unseen_ens_fullpose_iondrop010_pat5/diagnostics/validation_latest/residue_predictions.csv.gz \
         posechem=$PLB_SITEFUSION_ROOT/Output/Unseen_ens_posechem_pat5/diagnostics/validation_latest/residue_predictions.csv.gz \
         posechem_iondrop010=$PLB_SITEFUSION_ROOT/Output/Unseen_ens_posechem_iondrop010_pat5/diagnostics/validation_latest/residue_predictions.csv.gz \
  --out $PLB_SITEFUSION_ROOT/Output/ensemble/Unseen_four_model_pat5/valid_weight_sweep

python -m plb_sitefusion.ensemble eval-best \
  --pred fullpose=$PLB_SITEFUSION_ROOT/Output/Unseen_ens_fullpose_pat5/diagnostics/test_latest/residue_predictions.csv.gz \
         fullpose_iondrop010=$PLB_SITEFUSION_ROOT/Output/Unseen_ens_fullpose_iondrop010_pat5/diagnostics/test_latest/residue_predictions.csv.gz \
         posechem=$PLB_SITEFUSION_ROOT/Output/Unseen_ens_posechem_pat5/diagnostics/test_latest/residue_predictions.csv.gz \
         posechem_iondrop010=$PLB_SITEFUSION_ROOT/Output/Unseen_ens_posechem_iondrop010_pat5/diagnostics/test_latest/residue_predictions.csv.gz \
  --sweep $PLB_SITEFUSION_ROOT/Output/ensemble/Unseen_four_model_pat5/valid_weight_sweep/global_weight_sweep.csv \
  --out $PLB_SITEFUSION_ROOT/Output/ensemble/Unseen_four_model_pat5/test_best_valid_weight
```

### 5. Four-Variant Inference on New Inputs

```bash
python -m plb_sitefusion.predict \
  -if example/protein.fa \
  -ip example/pdb \
  -il example/smiles.txt \
  -op example/out_plb_sitefusion \
  --root $PLB_SITEFUSION_ROOT \
  --dataset Unseen \
  --fusion_weight_csv $PLB_SITEFUSION_ROOT/Output/ensemble/Unseen_four_model_pat5/test_best_valid_weight/selected_validation_weight.csv
```

See [`notebooks/reproduce_plb_sitefusion.ipynb`](notebooks/reproduce_plb_sitefusion.ipynb) for the full interactive pipeline.

## Acknowledgements

This codebase builds on the residue-graph--ligand interaction backbone of [LABind](https://github.com/ljquanlab/LABind) (MIT License) and uses pretrained models and tools from Ankh, MolFormer, AutoDock Vina, and MMseqs2.

## Citation

```bibtex
@inproceedings{meng2027plbsitefusion,
  title     = {PLB-SiteFusion: Protein--Ligand Binding Site Prediction via Complementary Model Variant Fusion},
  author    = {Meng, Yajie and Xiong, Lei and Jin, Shuting and Tang, Xianfang and Zhang, Zilong and Cui, Feifei and Peng, Lihong and Jin, Qiangguo and Wang, Bing and Wang, Peng and Xu, Junlin},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

## License

This project is released under the [MIT License](LICENSE).
