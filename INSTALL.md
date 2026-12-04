# Environment

The recommended setup uses Conda. `environment.yml` was exported from the 4090
training environment and includes the command-line tools used by the workflow,
including Open Babel, AutoDock Vina, and MMseqs2.

```bash
conda env create -f environment.yml
conda activate PLB-SiteFusion
```

`requirements.txt` lists the Python-level packages from the same environment for
reference. If installing with `pip`, install PyTorch 2.1.1 with the CUDA 11.8
wheel first:

```bash
pip install torch==2.1.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

External command-line tools still need to be installed separately for the full
feature-preparation pipeline:

```bash
conda install -c conda-forge openbabel vina mmseqs2
```

Pretrained model weights and trained checkpoints are not included in this
repository. Download pretrained Ankh and MolFormer weights from Hugging Face as
described in the README before feature extraction or inference.
