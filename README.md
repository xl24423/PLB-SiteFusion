# PLB-SiteFusion

Official implementation of the **AAAI 2027** paper:

**PLB-SiteFusion: Protein--Ligand Binding Site Prediction via Complementary Model Variant Fusion**  
Yajie Meng, Lei Xiong, Shuting Jin, Xianfang Tang, Zilong Zhang, Feifei Cui, Lihong Peng, Qiangguo Jin, Bing Wang\*, Peng Wang\*, Junlin Xu\*

## Overview

PLB-SiteFusion augments ligand-aware residue-graph--ligand interaction modeling with four complementary biological information sources: docking conformations, atom-type interaction chemistry, ion coordination, and MSA evolutionary conservation. It trains four model variants (`FullPose`, `FullPose-IonDrop`, `PoseChem`, `PoseChem-IonDrop`) with differentiated docking-geometry access and ion-coordination dropout, and combines their residue probability predictions via validation-guided weighted fusion.

> **Note:** Trained checkpoints, pretrained protein/molecule encoders, full benchmark feature caches, and large residue-level prediction dumps are not bundled directly in this repository due to file-size limits. Pretrained encoders can be downloaded automatically using `plb_sitefusion/download_weights.py`.

## Repository Layout

- `plb_sitefusion/`: model definition, data loading, feature preprocessing, training, inference, evaluation, and validation-guided ensemble fusion utilities.
- `configs/four_variants.json`: machine-readable definitions of the four model variants and the validation-set fusion-weight sweep protocol.
- `notebooks/reproduce_plb_sitefusion.ipynb`: end-to-end reproduction notebook covering preprocessing, training, evaluation, and fusion.
- `data/`: included label files under `data/Unseen/{train,validation}` (full benchmark splits and raw structures for DS1/LigBind, DS2/GPSite, and DS3/LABind follow their respective source benchmarks).
- `example/`: small example PDB structures, sequences, and ligand SMILES for testing feature preparation and inference.
- `tools/`: normalization statistics, ligand dictionaries, SMILES table, and lightweight external binaries (`mkdssp`, `msms`).
- `environment.yml`, `requirements.txt`, and `INSTALL.md`: Conda and pip environment specifications.

## Installation

See [`INSTALL.md`](INSTALL.md) for full details. The recommended setup uses Conda:

```bash
conda env create -f environment.yml
conda activate PLB-SiteFusion
```

Download pretrained weights (Ankh-large, MolFormer-XL, and optionally ESMFold) from Hugging Face before feature extraction or inference:

```bash
python -m plb_sitefusion.download_weights -o tools
# Optional mirror in China:
# HF_MIRROR=https://hf-mirror.com/ python -m plb_sitefusion.download_weights -o tools
```

## Expected Data Layout

Set `DATA_ROOT` in the notebook or set `PLB_SITEFUSION_ROOT` in the shell. Each dataset directory (`LigBind`, `GPSite`, or `Unseen`) follows this layout:

```text
DATA_ROOT/
  Unseen/
    label/train/train.fa
    label/validation/validation.fa
    label/test/*.fa
    protein.fa
    smiles.txt
    ligand.pkl
    source_pdb/*.pdb
    source_dssp/*.npy
    source_pos/*.npy
    ankh/*.npy
    pose/{train,valid,test}/.../posefeat.npz
    conservation_reweight/{train,valid,test}/*.npz
  Output/
```

## Usage

### 1. Train a model variant

Supported experiments (`PLB_SITEFUSION_EXPERIMENT`): `fullpose`, `fullpose_iondrop010`, `posechem`, `posechem_iondrop010`.

```bash
export PLB_SITEFUSION_ROOT=/path/to/plb_sitefusion_data
export PLB_SITEFUSION_DATASET=Unseen
export PLB_SITEFUSION_EXPERIMENT=fullpose_iondrop010
python -m plb_sitefusion.train
```

### 2. Evaluate a trained variant

```bash
python -m plb_sitefusion.evaluate --split validation
python -m plb_sitefusion.evaluate --split test
```

### 3. Validation-guided fusion of the four variants

Fusion weights are selected by grid search (step size 0.05) on validation-set predictions via `plb_sitefusion.ensemble sweep` and then applied to test predictions via `eval-best`:

```bash
python -m plb_sitefusion.ensemble sweep \
  --pred fullpose=/path/to/plb_sitefusion_data/Output/Unseen_ens_fullpose_pat5/diagnostics/validation_latest/residue_predictions.csv.gz \
         fullpose_iondrop010=/path/to/plb_sitefusion_data/Output/Unseen_ens_fullpose_iondrop010_pat5/diagnostics/validation_latest/residue_predictions.csv.gz \
         posechem=/path/to/plb_sitefusion_data/Output/Unseen_ens_posechem_pat5/diagnostics/validation_latest/residue_predictions.csv.gz \
         posechem_iondrop010=/path/to/plb_sitefusion_data/Output/Unseen_ens_posechem_iondrop010_pat5/diagnostics/validation_latest/residue_predictions.csv.gz \
  --out /path/to/plb_sitefusion_data/Output/ensemble/Unseen_four_model_pat5/valid_weight_sweep
```

```bash
python -m plb_sitefusion.ensemble eval-best \
  --pred fullpose=/path/to/plb_sitefusion_data/Output/Unseen_ens_fullpose_pat5/diagnostics/test_latest/residue_predictions.csv.gz \
         fullpose_iondrop010=/path/to/plb_sitefusion_data/Output/Unseen_ens_fullpose_iondrop010_pat5/diagnostics/test_latest/residue_predictions.csv.gz \
         posechem=/path/to/plb_sitefusion_data/Output/Unseen_ens_posechem_pat5/diagnostics/test_latest/residue_predictions.csv.gz \
         posechem_iondrop010=/path/to/plb_sitefusion_data/Output/Unseen_ens_posechem_iondrop010_pat5/diagnostics/test_latest/residue_predictions.csv.gz \
  --sweep /path/to/plb_sitefusion_data/Output/ensemble/Unseen_four_model_pat5/valid_weight_sweep/global_weight_sweep.csv \
  --out /path/to/plb_sitefusion_data/Output/ensemble/Unseen_four_model_pat5/test_best_valid_weight
```

For the full workflow—including feature extraction (PDB, docking poses, MSA conservation), training, validation, testing, and fusion—see [`notebooks/reproduce_plb_sitefusion.ipynb`](notebooks/reproduce_plb_sitefusion.ipynb).

## Acknowledgements

This codebase builds upon the residue-graph--ligand interaction backbone of [LABind](https://github.com/ljquanlab/LABind) (MIT License) and uses pretrained representations and tools from Ankh, MolFormer, AutoDock Vina, and MMseqs2.

## Citation

If you find this work useful, please cite:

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
