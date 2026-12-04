import pickle as pkl
import os
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
tool_dir = Path(os.environ.get('PLB_SITEFUSION_TOOLS_DIR', CODE_ROOT / 'tools'))
root_path = os.environ.get('PLB_SITEFUSION_ROOT', "data")
dataset = os.environ.get('PLB_SITEFUSION_DATASET', 'Unseen')

protein_lm_name = 'ankh'
protein_lm_dir = f'{root_path}/{dataset}/{protein_lm_name}'
protein_lm_max_path = str(tool_dir / f'{protein_lm_name}_max_repr.npy')
protein_lm_min_path = str(tool_dir / f'{protein_lm_name}_min_repr.npy')
if not os.path.exists(protein_lm_max_path):
    protein_lm_max_path = str(tool_dir / 'ankh_max_repr.npy')
if not os.path.exists(protein_lm_min_path):
    protein_lm_min_path = str(tool_dir / 'ankh_min_repr.npy')

protein_lm_max_repr = np.load(protein_lm_max_path)
protein_lm_min_repr = np.load(protein_lm_min_path)
dssp_max_repr = np.load(tool_dir / 'dssp_max_repr.npy')
dssp_min_repr = np.load(tool_dir / 'dssp_min_repr.npy')

use_dssp = True
ion_coord_dim = 18
pose_sidecar_dim = 80  # 6 geometry + 72 chemistry + geometry flag + chemistry flag
ligand_smiles_file = str(tool_dir / 'smiles.txt')
ligand_pkl_file = str(tool_dir / 'ligand.pkl')
lig_dict = pkl.load(open(ligand_pkl_file, 'rb')) if os.path.exists(ligand_pkl_file) else {}


def _env_bool(name, default):
    value = os.environ.get(name)
    if value is None or value == '':
        return default
    return value.strip().lower() in {'1', 'true', 'yes', 'y', 'on'}


def _env_float(name, default):
    value = os.environ.get(name)
    if value is None or value == '':
        return default
    return float(value)


def _env_int(name, default):
    value = os.environ.get(name)
    if value is None or value == '':
        return default
    return int(value)


def _experiment_overrides(name):
    presets = {
        'fullpose': {
            'use_pose_geom': True,
            'use_pose_chem': True,
            'ion_prior_dropout': 0.0,
            'output_suffix': 'ens_fullpose_pat5',
        },
        'fullpose_iondrop010': {
            'use_pose_geom': True,
            'use_pose_chem': True,
            'ion_prior_dropout': 0.10,
            'output_suffix': 'ens_fullpose_iondrop010_pat5',
        },
        'posechem': {
            'use_pose_geom': False,
            'use_pose_chem': True,
            'ion_prior_dropout': 0.0,
            'output_suffix': 'ens_posechem_pat5',
        },
        'posechem_iondrop010': {
            'use_pose_geom': False,
            'use_pose_chem': True,
            'ion_prior_dropout': 0.10,
            'output_suffix': 'ens_posechem_iondrop010_pat5',
        },
    }
    if name not in presets:
        raise ValueError(
            f'Unknown PLB_SITEFUSION_EXPERIMENT={name!r}. '
            f'Available: {", ".join(sorted(presets))}'
        )
    return presets[name]


experiment_name = os.environ.get('PLB_SITEFUSION_EXPERIMENT', 'fullpose_iondrop010')
experiment = _experiment_overrides(experiment_name)
use_pose_geom_default = _env_bool('PLB_SITEFUSION_USE_POSE_GEOM', experiment['use_pose_geom'])
use_pose_chem_default = _env_bool('PLB_SITEFUSION_USE_POSE_CHEM', experiment['use_pose_chem'])
ion_prior_dropout_default = _env_float('PLB_SITEFUSION_ION_PRIOR_DROPOUT', experiment['ion_prior_dropout'])
output_name_default = os.environ.get('PLB_SITEFUSION_OUTPUT_NAME', f"{dataset}_{experiment['output_suffix']}")
max_patience_default = int(os.environ.get('PLB_SITEFUSION_MAX_PATIENCE', '5'))

nn_config = {
    'train_file': f'{root_path}/{dataset}/label/train/train.fa',
    'test_file': f'{root_path}/{dataset}/label/test/test.fa',
    'valid_file': f'{root_path}/{dataset}/label/validation/validation.fa',
    'never_file': f'{root_path}/{dataset}/label/never/never.fa',
    'proj_dir': f'{root_path}/{dataset}/',
    'lig_dict': lig_dict,
    'pdb_class': 'source',

    'use_dssp': use_dssp,
    'dssp_max_repr': dssp_max_repr,
    'dssp_min_repr': dssp_min_repr,
    'protein_lm_name': protein_lm_name,
    'protein_lm_dir': protein_lm_dir,
    'protein_lm_max_repr': protein_lm_max_repr,
    'protein_lm_min_repr': protein_lm_min_repr,
    'ankh_max_repr': protein_lm_max_repr,
    'ankh_min_repr': protein_lm_min_repr,
    'ion_max_repr': np.load(tool_dir / 'ion_max_repr.npy'),
    'ion_min_repr': np.load(tool_dir / 'ion_min_repr.npy'),
    'ligand_smiles_file': ligand_smiles_file,
    'ion_coord_dim': ion_coord_dim,
    'ion_coord_radius': 8.0,
    'ion_prior_dropout': ion_prior_dropout_default,

    'rfeat_dim': int(
        (dssp_max_repr.shape[0] if use_dssp else 0)
        + protein_lm_max_repr.shape[0]
        + ion_coord_dim
    ),
    'ligand_dim': 768,
    'hidden_dim': 256,
    'heads': 4,
    'augment_eps': 0.1,
    'rbf_num': 8,
    'top_k': 30,
    'attn_drop': 0.1,
    'dropout': 0.1,
    'rfeat_hidden_dim': None,
    'rfeat_dropout': 0.0,
    'num_layers': 4,
    'lr': 0.0001,

    'pose_geom_dir': f'{root_path}/{dataset}/pose',
    'pose_geom_dim': pose_sidecar_dim,
    'use_pose_geom': use_pose_geom_default,
    'use_pose_chem': use_pose_chem_default,
    'conservation_dir': f'{root_path}/{dataset}/conservation_reweight',
    'conservation_dim': 8,
    'conservation_alpha': 0.05,
    'conservation_alpha_max': 0.1,
    'conservation_dropout': 0.1,
    'experiment_name': experiment_name,
    'output_name': output_name_default,
    'batch_size': _env_int('PLB_SITEFUSION_BATCH_SIZE', 4),
    'num_workers': _env_int('PLB_SITEFUSION_NUM_WORKERS', 8),
    'pin_memory': True,
    'persistent_workers': True,
    'prefetch_factor': _env_int('PLB_SITEFUSION_PREFETCH_FACTOR', 4),
    'max_patience': max_patience_default,
    'use_ema': True,
    'ema_decay': 0.999,
    'use_ema_consistency': True,
    'consistency_lambda': 0.2,
    'consistency_start_epoch': 1,
    'consistency_ramp_epochs': 0,
    'resume_training': _env_bool('PLB_SITEFUSION_RESUME_TRAINING', False),
    'resume_checkpoint': '',
    'save_resume_checkpoint': _env_bool('PLB_SITEFUSION_SAVE_RESUME_CHECKPOINT', True),
    'device_ids': [0],
}

pretrain_path = {
    'esmfold_path': str(tool_dir / 'esmfold_v1'),
    'ankh_path': str(tool_dir / 'ankh-large'),
    'protein_lm_dir': protein_lm_dir,
    'molformer_path': str(tool_dir / 'MoLFormer-XL-both-10pct'),
    'model_path': f'{root_path}/model/Unseen/',
}
