import os

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import nn_config


try:
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.warning')
except Exception:
    pass


data_class = nn_config['pdb_class']

METAL_ELEMENTS = {
    'LI', 'NA', 'K', 'RB', 'CS', 'BE', 'MG', 'CA', 'SR', 'BA',
    'SC', 'TI', 'V', 'CR', 'MN', 'FE', 'CO', 'NI', 'CU', 'ZN',
    'Y', 'ZR', 'MO', 'RU', 'RH', 'PD', 'AG', 'CD', 'W', 'PT', 'AU', 'HG',
    'AL', 'GA', 'IN', 'SN', 'PB',
}
ALKALI_ALKALINE_ELEMENTS = {'LI', 'NA', 'K', 'RB', 'CS', 'BE', 'MG', 'CA', 'SR', 'BA'}
TRANSITION_METAL_ELEMENTS = {
    'SC', 'TI', 'V', 'CR', 'MN', 'FE', 'CO', 'NI', 'CU', 'ZN',
    'Y', 'ZR', 'MO', 'RU', 'RH', 'PD', 'AG', 'CD', 'W', 'PT', 'AU', 'HG',
}
HALIDE_ELEMENTS = {'F', 'CL', 'BR', 'I'}
ELEMENT_SYMBOLS = METAL_ELEMENTS | HALIDE_ELEMENTS | {'B', 'C', 'N', 'O', 'P', 'S', 'SE'}
COORD_RESIDUES = set('HCDE')
ACIDIC_RESIDUES = set('DE')
HIS_CYS_RESIDUES = set('HC')
POLAR_DONOR_RESIDUES = set('STYNQ')
BASIC_RESIDUES = set('KR')
AROMATIC_RESIDUES = set('FYW')


def _single_atom_element(lig, smiles):
    if smiles:
        try:
            from rdkit import Chem
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                heavy_atoms = [atom for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1]
                if len(heavy_atoms) == 1:
                    return heavy_atoms[0].GetSymbol().upper()
                return None
        except Exception:
            pass

    lig_key = ''.join(ch for ch in str(lig).upper() if ch.isalpha())
    if lig_key in ELEMENT_SYMBOLS:
        return lig_key
    if len(lig_key) > 1 and lig_key[:2] in ELEMENT_SYMBOLS:
        return lig_key[:2]
    if len(lig_key) > 0 and lig_key[:1] in ELEMENT_SYMBOLS:
        return lig_key[:1]
    return None


def _residue_points(xyz):
    points = xyz[:, 1, :].astype(np.float32)
    valid = np.isfinite(points).all(axis=1) & (np.abs(points).sum(axis=1) > 0)
    fallback = points[valid].mean(axis=0) if valid.any() else np.zeros(3, dtype=np.float32)
    points[~valid] = fallback
    return points, valid


def _build_ion_coordination_features(seq, xyz, lig, smiles, n_res, dim=18, radius=8.0):
    out = np.zeros((n_res, dim), dtype=np.float32)
    element = _single_atom_element(lig, smiles)
    if element is None:
        return out

    seq = (seq or '').strip().upper()
    residues = np.asarray(list(seq[:n_res].ljust(n_res, 'X')))
    is_metal = float(element in METAL_ELEMENTS)
    is_alkaline = float(element in ALKALI_ALKALINE_ELEMENTS)
    is_transition = float(element in TRANSITION_METAL_ELEMENTS)
    is_halide = float(element in HALIDE_ELEMENTS)

    acidic = np.isin(residues, list(ACIDIC_RESIDUES)).astype(np.float32)
    his = (residues == 'H').astype(np.float32)
    cys = (residues == 'C').astype(np.float32)
    polar = np.isin(residues, list(POLAR_DONOR_RESIDUES)).astype(np.float32)
    basic = np.isin(residues, list(BASIC_RESIDUES)).astype(np.float32)
    aromatic = np.isin(residues, list(AROMATIC_RESIDUES)).astype(np.float32)
    coord = np.isin(residues, list(COORD_RESIDUES)).astype(np.float32)

    points, valid = _residue_points(xyz)
    dist = np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(axis=-1))
    neigh = ((dist <= float(radius)) & (dist > 1e-6) & valid[:, None] & valid[None, :]).astype(np.float32)
    local_coord = np.clip(neigh @ coord / 6.0, 0.0, 1.0)
    local_acidic = np.clip(neigh @ acidic / 6.0, 0.0, 1.0)
    local_his_cys = np.clip(neigh @ (his + cys) / 4.0, 0.0, 1.0)
    local_polar = np.clip(neigh @ polar / 8.0, 0.0, 1.0)
    local_density = np.clip(neigh.sum(axis=1) / 24.0, 0.0, 1.0)

    metal_prior = np.clip(coord + 0.5 * polar + local_coord, 0.0, 1.0)
    alkaline_prior = np.clip(acidic + 0.5 * polar + local_acidic, 0.0, 1.0)
    halide_prior = np.clip(basic + 0.5 * polar + 0.25 * aromatic, 0.0, 1.0)
    ligand_prior = (
        is_transition * metal_prior
        + is_alkaline * alkaline_prior
        + is_halide * halide_prior
        + (1.0 - max(is_metal, is_halide)) * np.clip(coord + polar, 0.0, 1.0)
    )
    ligand_prior = np.clip(ligand_prior, 0.0, 1.0)

    features = [
        np.ones(n_res, dtype=np.float32),
        np.full(n_res, is_metal, dtype=np.float32),
        np.full(n_res, is_alkaline, dtype=np.float32),
        np.full(n_res, is_transition, dtype=np.float32),
        np.full(n_res, is_halide, dtype=np.float32),
        acidic,
        his,
        cys,
        polar,
        basic,
        aromatic,
        coord,
        local_coord,
        local_acidic,
        local_his_cys,
        local_polar,
        1.0 - local_density,
        ligand_prior.astype(np.float32),
    ]
    feat = np.stack(features, axis=1).astype(np.float32)
    out[:, :min(dim, feat.shape[1])] = feat[:, :min(dim, feat.shape[1])]
    return out


class readData(Dataset):
    def __init__(
        self,
        name_list,
        proj_dir,
        lig_dict,
        true_file,
        pose_geom_dir=None,
        pose_geom_dim=5,
        conservation_dir=None,
        conservation_dim=8,
    ):
        self.label_dict = self._read(true_file, skew=1)
        self.seq_dict = self._read_seq(true_file, skew=1)
        self.name_list = name_list if name_list is not None else list(self.label_dict.keys())
        self.proj_dir = proj_dir
        self.lig_dict = lig_dict
        self.pose_geom_dir = pose_geom_dir
        self.pose_geom_dim = int(pose_geom_dim)
        self.conservation_dir = conservation_dir
        self.conservation_dim = int(conservation_dim)
        self.pose_base_dim = 6
        self.pose_chem_dim = 72
        self.pose_flag_dim = 2
        self.use_extra = pose_geom_dir is not None
        self.use_dssp = bool(nn_config.get('use_dssp', True))
        self.ion_coord_dim = int(nn_config.get('ion_coord_dim', 18))
        self.ion_coord_radius = float(nn_config.get('ion_coord_radius', 8.0))
        self.ligand_smiles = self._read_ligand_smiles(nn_config.get('ligand_smiles_file'))

    def __len__(self):
        return len(self.name_list)

    def __getitem__(self, idx):
        name, lig = self.name_list[idx]

        dssp_file = os.path.join(self.proj_dir, f'{data_class}_dssp', f'{name}.npy')
        xyz_file = os.path.join(self.proj_dir, f'{data_class}_pos', f'{name}.npy')

        if self.use_dssp and not os.path.exists(dssp_file):
            print(f'[SKIP_MISSING] {name} {lig}: dssp missing: {dssp_file}', flush=True)
            return None
        if not os.path.exists(xyz_file):
            print(f'[SKIP_MISSING] {name} {lig}: pos missing: {xyz_file}', flush=True)
            return None
        if (name, lig) not in self.label_dict:
            print(f'[SKIP_MISSING] {name} {lig}: label missing', flush=True)
            return None

        try:
            dssp = self.Normalize(np.load(dssp_file), nn_config['dssp_max_repr'], nn_config['dssp_min_repr']) if self.use_dssp else None
            protein_lm = self.NormalizeProteinLM(np.load(self._protein_lm_file(name)))
            xyz = np.load(xyz_file)
            ligand = self._load_ligand(lig)
        except Exception as e:
            print(f'[SKIP_LOAD_ERROR] {name} {lig}: {e}', flush=True)
            return None

        if self.use_dssp and dssp.shape[0] != protein_lm.shape[0]:
            print(
                f'[SKIP_LEN_MISMATCH] {name} {lig}: dssp={dssp.shape} protein_lm={protein_lm.shape}',
                flush=True,
            )
            return None

        feature = np.concatenate([dssp, protein_lm], axis=1).astype(np.float32) if self.use_dssp else protein_lm.astype(np.float32)
        seq = self.seq_dict.get((name, lig), '')
        ion_coord = _build_ion_coordination_features(
            seq,
            xyz,
            lig,
            self.ligand_smiles.get(lig),
            feature.shape[0],
            dim=self.ion_coord_dim,
            radius=self.ion_coord_radius,
        )
        feature = np.concatenate([feature, ion_coord], axis=1).astype(np.float32)

        y_true = np.asarray(list(self.label_dict[(name, lig)]), dtype=int)

        if xyz.shape[0] != feature.shape[0] or y_true.shape[0] != feature.shape[0]:
            print(
                f'[SKIP_LEN_MISMATCH] {name} {lig}: feature={feature.shape} xyz={xyz.shape} y={y_true.shape}',
                flush=True,
            )
            return None

        conservation_feat = self._load_conservation_feat(name, feature.shape[0])

        if not self.use_extra and conservation_feat is None:
            return feature, ligand, xyz, y_true

        pose_feat = self._load_pose_sidecar_feat(name, lig, feature.shape[0]) if self.use_extra else None
        items = [feature, ligand, xyz]
        if pose_feat is not None:
            items.append(pose_feat)
        if conservation_feat is not None:
            items.append(conservation_feat)
        items.append(y_true)
        return tuple(items)

    def _load_ligand(self, lig):
        if self.lig_dict is None or lig not in self.lig_dict:
            raise KeyError(f'Missing MolFormer ligand embedding for {lig}')
        ligand = self.Normalize(self.lig_dict[lig], nn_config['ion_max_repr'], nn_config['ion_min_repr'])
        return ligand.astype(np.float32)

    def _read_ligand_smiles(self, path):
        smiles = {}
        if not path or not os.path.exists(path):
            return smiles
        with open(path, errors='ignore') as f:
            for line in f:
                parts = line.strip().split(maxsplit=1)
                if len(parts) == 2:
                    smiles[parts[0]] = parts[1]
        return smiles

    def _protein_lm_file(self, name):
        feature_dir = nn_config.get('protein_lm_dir')
        if feature_dir:
            path = os.path.join(feature_dir, f'{name}.npy')
            if os.path.exists(path):
                return path

        feature_name = nn_config.get('protein_lm_name', 'ankh')
        path = os.path.join(self.proj_dir, feature_name, f'{name}.npy')
        if os.path.exists(path):
            return path

        raise FileNotFoundError(
            f'Missing {feature_name} feature for {name}. Checked: '
            f'{os.path.join(str(feature_dir), name + ".npy") if feature_dir else None}, {path}'
        )

    def _find_pose_file(self, name, lig):
        root = self.pose_geom_dir
        if root is None:
            return None

        candidates = []
        for split in ['train', 'valid', 'validation', 'test']:
            candidates.extend([
                os.path.join(root, split, name, f'{name}_posefeat.npz'),
                os.path.join(root, split, name, f'{name}.npz'),
                os.path.join(root, split, name, f'{name}_{lig}_posefeat.npz'),
                os.path.join(root, split, name, f'{name}_{lig}.npz'),
            ])

        candidates.extend([
            os.path.join(root, name, f'{name}_posefeat.npz'),
            os.path.join(root, name, f'{name}.npz'),
            os.path.join(root, f'{name}_posefeat.npz'),
            os.path.join(root, f'{name}.npz'),
            os.path.join(root, f'{name}_{lig}_posefeat.npz'),
            os.path.join(root, f'{name}_{lig}.npz'),
        ])

        for path in candidates:
            if os.path.exists(path):
                return path
        return None

    def _find_conservation_file(self, name):
        root = self.conservation_dir
        if root is None:
            return None

        candidates = []
        for split in ['train', 'valid', 'validation', 'test']:
            candidates.extend([
                os.path.join(root, split, name, f'{name}_consfeat.npz'),
                os.path.join(root, split, name, f'{name}.npz'),
                os.path.join(root, split, f'{name}_consfeat.npz'),
                os.path.join(root, split, f'{name}.npz'),
            ])
        candidates.extend([
            os.path.join(root, name, f'{name}_consfeat.npz'),
            os.path.join(root, name, f'{name}.npz'),
            os.path.join(root, f'{name}_consfeat.npz'),
            os.path.join(root, f'{name}.npz'),
        ])

        for path in candidates:
            if os.path.exists(path):
                return path
        return None

    def _load_conservation_feat(self, name, n_res):
        out = np.zeros((n_res, self.conservation_dim), dtype=np.float32)
        path = self._find_conservation_file(name)
        if path is None:
            return out
        obj = np.load(path, allow_pickle=True)
        if not isinstance(obj, np.lib.npyio.NpzFile) or 'conservation_feat' not in obj.files:
            return out
        arr = np.asarray(obj['conservation_feat'], dtype=np.float32)
        if arr.ndim != 2 or arr.shape[-1] != self.conservation_dim:
            raise ValueError(
                f'Bad conservation_feat for {name}: got {arr.shape}, '
                f'expected last dim={self.conservation_dim}; path={path}'
            )
        if arr.shape[0] != n_res:
            raise ValueError(f'Bad conservation length for {name}: got {arr.shape[0]}, expected {n_res}; path={path}')
        out[:] = arr
        out[~np.isfinite(out)] = 0.0
        return out.astype(np.float32)

    def _load_npz_or_npy(self, path, keys):
        if path is None or not os.path.exists(path):
            return None
        obj = np.load(path, allow_pickle=True)
        if isinstance(obj, np.lib.npyio.NpzFile):
            for key in keys:
                if key in obj:
                    arr = obj[key]
                    if hasattr(arr, 'shape') and arr.ndim == 2:
                        return arr
            return None
        return obj

    def _load_pose_sidecar_feat(self, name, lig, n_res):
        """Return unified sidecar [N, 80].

        Layout:
            0:6    normalized pose geometry
            6:78   normalized interaction_chem_feat
            78     geometry_available flag
            79     chemistry_available flag
        """
        geom, geom_available = self._load_pose_geom6_feat(name, lig, n_res)
        chem, chem_available = self._load_interaction_chem72_feat(name, lig, n_res)

        out = np.zeros((n_res, self.pose_geom_dim), dtype=np.float32)
        out[:, :self.pose_base_dim] = geom[:, :self.pose_base_dim]
        out[:, self.pose_base_dim:self.pose_base_dim + self.pose_chem_dim] = chem[:, :self.pose_chem_dim]
        out[:, self.pose_base_dim + self.pose_chem_dim] = float(geom_available)
        out[:, self.pose_base_dim + self.pose_chem_dim + 1] = float(chem_available)
        return out.astype(np.float32)

    def _load_pose_geom6_feat(self, name, lig, n_res):
        path = self._find_pose_file(name, lig)
        arr = self._load_npz_or_npy(
            path,
            keys=['pose_geom_feat', 'residue_geom_feat', 'pose_feat', 'feat', 'x'],
        )
        out = np.zeros((n_res, self.pose_base_dim), dtype=np.float32)
        if arr is None:
            return out, False

        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(-1, min(self.pose_base_dim, max(1, arr.shape[0])))

        if arr.shape[-1] not in (5, 6, self.pose_geom_dim):
            raise ValueError(
                f'Bad pose_geom_feat dim for {name} {lig}: got {arr.shape}, '
                f'expected last dim 5, 6, or {self.pose_geom_dim}; path={path}'
            )

        m = min(n_res, arr.shape[0])
        if arr.shape[-1] == self.pose_geom_dim:
            out[:m] = arr[:m, :self.pose_base_dim]
        else:
            out[:m, :min(self.pose_base_dim, arr.shape[-1])] = arr[:m, :min(self.pose_base_dim, arr.shape[-1])]
            out = self._normalize_pose_geom6(out, source_dim=arr.shape[-1])
        return out.astype(np.float32), bool(np.abs(out).sum() > 0)

    def _normalize_pose_geom6(self, arr, source_dim=None):
        arr = np.asarray(arr, dtype=np.float32)
        source_dim = int(source_dim or arr.shape[-1])
        out = np.zeros_like(arr, dtype=np.float32)

        pose5 = arr[:, :5]
        valid = np.abs(pose5).sum(axis=-1) > 0
        if valid.any():
            dist = pose5[:, :2].copy()
            dist = np.clip(dist, 0.0, 30.0)
            dist = np.log1p(dist) / np.log1p(30.0)
            flags = (pose5[:, 2:5] > 0.5).astype(np.float32)

            out[:, :2] = dist
            out[:, 2:5] = flags
            if source_dim >= 6:
                out[:, 5] = (arr[:, 5] > 0.5).astype(np.float32)
            else:
                out[:, 5] = valid.astype(np.float32)
            out[~valid] = 0.0
        return out.astype(np.float32)

    def _load_interaction_chem72_feat(self, name, lig, n_res):
        path = self._find_pose_file(name, lig)
        out = np.zeros((n_res, self.pose_chem_dim), dtype=np.float32)
        if path is None or not os.path.exists(path):
            return out, False

        obj = np.load(path, allow_pickle=True)
        chem_key = 'interaction_chem_feat'
        if not isinstance(obj, np.lib.npyio.NpzFile) or chem_key not in obj.files:
            return out, False

        arr = np.asarray(obj[chem_key], dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f'Bad {chem_key} for {name} {lig}: got {arr.shape}, path={path}')

        m = min(n_res, arr.shape[0])
        width = min(self.pose_chem_dim, arr.shape[-1])
        out[:m, :width] = arr[:m, :width]

        dist_idx = []
        names_key = 'interaction_chem_names'
        if names_key in obj.files:
            try:
                names = [str(x) for x in np.asarray(obj[names_key], dtype=object).reshape(-1)]
            except (ImportError, ModuleNotFoundError):
                names = []
            dist_idx = [i for i, field_name in enumerate(names[:width]) if 'dist' in field_name]
        if not dist_idx:
            for base in range(0, min(48, width), 4):
                dist_idx.extend([base, base + 1])
            for base in range(48, width, 3):
                dist_idx.extend([base, base + 1])
            dist_idx = [i for i in dist_idx if i < width]

        if dist_idx:
            out[:, dist_idx] = np.clip(out[:, dist_idx], 0.0, 30.0)
            out[:, dist_idx] = np.log1p(out[:, dist_idx]) / np.log1p(30.0)

        if 'interaction_chem_available' in obj.files:
            available = bool(np.asarray(obj['interaction_chem_available']).item())
        else:
            available = bool(np.abs(out).sum() > 0)
        return out.astype(np.float32), available


    def Normalize(self, arr, max_value, min_value):
        scalar = max_value - min_value
        scalar[scalar == 0] = 1
        return (arr - min_value) / scalar

    def NormalizeProteinLM(self, arr):
        return self.Normalize(arr, nn_config['protein_lm_max_repr'], nn_config['protein_lm_min_repr']).astype(np.float32)

    def collate_fn(self, batch):
        batch = [x for x in batch if x is not None]
        if len(batch) == 0:
            return None

        features, ligands, xyzs = zip(*[sample[:3] for sample in batch])
        y_trues = [sample[-1] for sample in batch]
        pose_feats = None
        cons_feats = None

        for item_idx, item in enumerate(batch[0][3:-1]):
            values = [sample[3 + item_idx] for sample in batch]
            first = values[0]
            last_dim = int(first.shape[-1])
            if last_dim == self.pose_geom_dim and pose_feats is None:
                pose_feats = values
            elif last_dim == self.conservation_dim and cons_feats is None:
                cons_feats = values
            else:
                raise ValueError(f'Unexpected optional feature shape in batch: {first.shape}')

        maxlen = max(f.shape[0] for f in features)
        batch_feat, batch_xyz, batch_mask, batch_y_true = [], [], [], []
        batch_pose = [] if pose_feats is not None else None
        batch_cons = [] if cons_feats is not None else None
        batch_ligand = torch.tensor(np.stack(ligands), dtype=torch.float)

        for i in range(len(batch)):
            n = features[i].shape[0]
            batch_feat.append(self._padding(features[i], maxlen))
            batch_xyz.append(self._padding(xyzs[i], maxlen))

            mask = np.zeros(maxlen, dtype=np.int64)
            mask[:n] = 1
            batch_mask.append(torch.tensor(mask, dtype=torch.long))

            y = np.zeros(maxlen, dtype=np.float32)
            y[:y_trues[i].shape[0]] = y_trues[i]
            batch_y_true.append(torch.tensor(y, dtype=torch.float))

            if pose_feats is not None:
                pose_pad = np.zeros((maxlen, self.pose_geom_dim), dtype=np.float32)
                if pose_feats[i] is not None:
                    pose_pad[:n] = pose_feats[i][:n]
                pose_pad = pose_pad * mask[:, None].astype(np.float32)
                batch_pose.append(torch.tensor(pose_pad, dtype=torch.float))
            if cons_feats is not None:
                cons_pad = np.zeros((maxlen, self.conservation_dim), dtype=np.float32)
                if cons_feats[i] is not None:
                    cons_pad[:n] = cons_feats[i][:n]
                cons_pad = cons_pad * mask[:, None].astype(np.float32)
                batch_cons.append(torch.tensor(cons_pad, dtype=torch.float))
        output = [
            torch.stack(batch_feat),
            batch_ligand,
            torch.stack(batch_xyz),
        ]
        if batch_pose is not None:
            output.append(torch.stack(batch_pose))
        if batch_cons is not None:
            output.append(torch.stack(batch_cons))
        output.extend([
            torch.stack(batch_mask),
            torch.stack(batch_y_true),
        ])
        return tuple(output)


    def _padding(self, arr, maxlen=1500):
        padded = np.zeros((maxlen, *arr.shape[1:]), dtype=np.float32)
        padded[:arr.shape[0]] = arr
        return torch.tensor(padded, dtype=torch.float)

    def _read(self, file_name, skew=0):
        lab_dict = {}
        with open(file_name, 'r') as file:
            content = file.readlines()
            for idx in range(len(content))[::2 + skew]:
                name = content[idx].replace('>', '').replace('\n', '')
                pid, lig = name.split(' ')[0], name.split(' ')[1]
                lab = content[idx + 1 + skew].replace('\n', '')
                lab_dict[(pid, lig)] = lab
        return lab_dict

    def _read_seq(self, file_name, skew=0):
        seq_dict = {}
        with open(file_name, 'r') as file:
            content = file.readlines()
            for idx in range(len(content))[::2 + skew]:
                name = content[idx].replace('>', '').replace('\n', '')
                pid, lig = name.split(' ')[0], name.split(' ')[1]
                seq = content[idx + 1].replace('\n', '').strip()
                seq_dict[(pid, lig)] = seq
        return seq_dict


class LoadData(Dataset):
    def __init__(
        self,
        name_list,
        proj_dir,
        lig_dict=None,
        repr_dict=None,
        seq_dict=None,
        pose_geom_dir=None,
        conservation_dir=None,
    ):
        self.name_list = name_list
        self.proj_dir = proj_dir
        self.repr_dict = repr_dict
        self.lig_dict = lig_dict
        self.seq_dict = seq_dict or {}
        self.use_dssp = bool(nn_config.get('use_dssp', True))
        self.ion_coord_dim = int(nn_config.get('ion_coord_dim', 18))
        self.ion_coord_radius = float(nn_config.get('ion_coord_radius', 8.0))
        self.ligand_smiles = self._read_ligand_smiles(os.path.join(proj_dir, 'smiles.txt'))
        self.pose_geom_dir = pose_geom_dir or os.path.join(proj_dir, 'pose')
        if not os.path.exists(self.pose_geom_dir):
            self.pose_geom_dir = None
        self.pose_geom_dim = int(nn_config.get('pose_geom_dim', 80))
        self.pose_base_dim = 6
        self.pose_chem_dim = 72
        self.use_extra = self.pose_geom_dir is not None

        default_conservation_dir = os.path.join(proj_dir, 'conservation_reweight')
        self.conservation_dir = conservation_dir or default_conservation_dir
        self.conservation_dim = int(nn_config.get('conservation_dim', 8))

    def __len__(self):
        return len(self.name_list)

    def __getitem__(self, idx):
        name, lig = self.name_list[idx]
        dssp = None
        if self.use_dssp:
            dssp = self.Normalize(np.load(f'{self.proj_dir}/dssp/{name}.npy'), self.repr_dict['dssp_max_repr'], self.repr_dict['dssp_min_repr'])
        feature_name = nn_config.get('protein_lm_name', 'ankh')
        protein_lm = self.NormalizeProteinLM(np.load(os.path.join(self.proj_dir, feature_name, name + '.npy')))
        feature = np.concatenate([dssp, protein_lm], axis=1).astype(np.float32) if self.use_dssp else protein_lm.astype(np.float32)
        xyz = np.load(os.path.join(self.proj_dir, 'pos', name + '.npy'))
        seq = self.seq_dict.get(name) or self.seq_dict.get((name, lig), '')
        ion_coord = _build_ion_coordination_features(
            seq,
            xyz,
            lig,
            self.ligand_smiles.get(lig),
            feature.shape[0],
            dim=self.ion_coord_dim,
            radius=self.ion_coord_radius,
        )
        feature = np.concatenate([feature, ion_coord], axis=1).astype(np.float32)
        ligand = self._load_ligand(lig)
        items = [name, lig, feature, ligand, xyz]
        if self.use_extra:
            items.append(self._load_pose_sidecar_feat(name, lig, feature.shape[0]))
        items.append(self._load_conservation_feat(name, feature.shape[0]))
        return tuple(items)

    def _find_pose_file(self, name, lig):
        root = self.pose_geom_dir
        if root is None:
            return None

        candidates = []
        for split in ['train', 'valid', 'validation', 'test', 'prediction']:
            candidates.extend([
                os.path.join(root, split, name, f'{name}_posefeat.npz'),
                os.path.join(root, split, name, f'{name}.npz'),
                os.path.join(root, split, name, f'{name}_{lig}_posefeat.npz'),
                os.path.join(root, split, name, f'{name}_{lig}.npz'),
            ])

        candidates.extend([
            os.path.join(root, name, f'{name}_posefeat.npz'),
            os.path.join(root, name, f'{name}.npz'),
            os.path.join(root, f'{name}_posefeat.npz'),
            os.path.join(root, f'{name}.npz'),
            os.path.join(root, f'{name}_{lig}_posefeat.npz'),
            os.path.join(root, f'{name}_{lig}.npz'),
        ])

        for path in candidates:
            if os.path.exists(path):
                return path
        return None

    def _find_conservation_file(self, name):
        root = self.conservation_dir
        if root is None:
            return None

        candidates = []
        for split in ['train', 'valid', 'validation', 'test', 'prediction']:
            candidates.extend([
                os.path.join(root, split, name, f'{name}_consfeat.npz'),
                os.path.join(root, split, name, f'{name}.npz'),
                os.path.join(root, split, f'{name}_consfeat.npz'),
                os.path.join(root, split, f'{name}.npz'),
            ])
        candidates.extend([
            os.path.join(root, name, f'{name}_consfeat.npz'),
            os.path.join(root, name, f'{name}.npz'),
            os.path.join(root, f'{name}_consfeat.npz'),
            os.path.join(root, f'{name}.npz'),
        ])

        for path in candidates:
            if os.path.exists(path):
                return path
        return None

    def _load_conservation_feat(self, name, n_res):
        out = np.zeros((n_res, self.conservation_dim), dtype=np.float32)
        path = self._find_conservation_file(name)
        if path is None:
            return out
        obj = np.load(path, allow_pickle=True)
        if not isinstance(obj, np.lib.npyio.NpzFile) or 'conservation_feat' not in obj:
            return out
        arr = np.asarray(obj['conservation_feat'], dtype=np.float32)
        if arr.ndim != 2 or arr.shape[-1] != self.conservation_dim:
            raise ValueError(
                f'Bad conservation_feat for {name}: got {arr.shape}, '
                f'expected last dim={self.conservation_dim}; path={path}'
            )
        if arr.shape[0] != n_res:
            raise ValueError(f'Bad conservation length for {name}: got {arr.shape[0]}, expected {n_res}; path={path}')
        out[:] = arr
        out[~np.isfinite(out)] = 0.0
        return out.astype(np.float32)

    def _load_npz_or_npy(self, path, keys):
        if path is None or not os.path.exists(path):
            return None
        obj = np.load(path, allow_pickle=True)
        if isinstance(obj, np.lib.npyio.NpzFile):
            for key in keys:
                if key in obj:
                    arr = obj[key]
                    if hasattr(arr, 'shape') and arr.ndim == 2:
                        return arr
            return None
        return obj

    def _load_pose_sidecar_feat(self, name, lig, n_res):
        geom, geom_available = self._load_pose_geom6_feat(name, lig, n_res)
        chem, chem_available = self._load_interaction_chem72_feat(name, lig, n_res)

        out = np.zeros((n_res, self.pose_geom_dim), dtype=np.float32)
        out[:, :self.pose_base_dim] = geom[:, :self.pose_base_dim]
        out[:, self.pose_base_dim:self.pose_base_dim + self.pose_chem_dim] = chem[:, :self.pose_chem_dim]
        out[:, self.pose_base_dim + self.pose_chem_dim] = float(geom_available)
        out[:, self.pose_base_dim + self.pose_chem_dim + 1] = float(chem_available)
        return out.astype(np.float32)

    def _load_pose_geom6_feat(self, name, lig, n_res):
        path = self._find_pose_file(name, lig)
        arr = self._load_npz_or_npy(
            path,
            keys=['pose_geom_feat', 'residue_geom_feat', 'pose_feat', 'feat', 'x'],
        )
        out = np.zeros((n_res, self.pose_base_dim), dtype=np.float32)
        if arr is None:
            return out, False

        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(-1, min(self.pose_base_dim, max(1, arr.shape[0])))
        if arr.shape[-1] not in (5, 6, self.pose_geom_dim):
            raise ValueError(
                f'Bad pose_geom_feat dim for {name} {lig}: got {arr.shape}, '
                f'expected last dim 5, 6, or {self.pose_geom_dim}; path={path}'
            )

        m = min(n_res, arr.shape[0])
        if arr.shape[-1] == self.pose_geom_dim:
            out[:m] = arr[:m, :self.pose_base_dim]
        else:
            out[:m, :min(self.pose_base_dim, arr.shape[-1])] = arr[:m, :min(self.pose_base_dim, arr.shape[-1])]
            out = self._normalize_pose_geom6(out, source_dim=arr.shape[-1])
        return out.astype(np.float32), bool(np.abs(out).sum() > 0)

    def _normalize_pose_geom6(self, arr, source_dim=None):
        arr = np.asarray(arr, dtype=np.float32)
        source_dim = int(source_dim or arr.shape[-1])
        out = np.zeros_like(arr, dtype=np.float32)

        pose5 = arr[:, :5]
        valid = np.abs(pose5).sum(axis=-1) > 0
        if valid.any():
            dist = pose5[:, :2].copy()
            dist = np.clip(dist, 0.0, 30.0)
            dist = np.log1p(dist) / np.log1p(30.0)
            flags = (pose5[:, 2:5] > 0.5).astype(np.float32)

            out[:, :2] = dist
            out[:, 2:5] = flags
            if source_dim >= 6:
                out[:, 5] = (arr[:, 5] > 0.5).astype(np.float32)
            else:
                out[:, 5] = valid.astype(np.float32)
            out[~valid] = 0.0
        return out.astype(np.float32)

    def _load_interaction_chem72_feat(self, name, lig, n_res):
        path = self._find_pose_file(name, lig)
        out = np.zeros((n_res, self.pose_chem_dim), dtype=np.float32)
        if path is None or not os.path.exists(path):
            return out, False

        obj = np.load(path, allow_pickle=True)
        chem_key = 'interaction_chem_feat'
        if not isinstance(obj, np.lib.npyio.NpzFile) or chem_key not in obj:
            return out, False

        arr = np.asarray(obj[chem_key], dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f'Bad {chem_key} for {name} {lig}: got {arr.shape}, path={path}')

        m = min(n_res, arr.shape[0])
        width = min(self.pose_chem_dim, arr.shape[-1])
        out[:m, :width] = arr[:m, :width]

        dist_idx = []
        names_key = 'interaction_chem_names'
        if names_key in obj:
            names = [str(x) for x in np.asarray(obj[names_key], dtype=object).reshape(-1)]
            dist_idx = [i for i, field_name in enumerate(names[:width]) if 'dist' in field_name]
        if not dist_idx:
            for base in range(0, min(48, width), 4):
                dist_idx.extend([base, base + 1])
            for base in range(48, width, 3):
                dist_idx.extend([base, base + 1])
            dist_idx = [i for i in dist_idx if i < width]

        if dist_idx:
            out[:, dist_idx] = np.clip(out[:, dist_idx], 0.0, 30.0)
            out[:, dist_idx] = np.log1p(out[:, dist_idx]) / np.log1p(30.0)

        if 'interaction_chem_available' in obj:
            available = bool(np.asarray(obj['interaction_chem_available']).item())
        else:
            available = bool(np.abs(out).sum() > 0)
        return out.astype(np.float32), available

    def _load_ligand(self, lig):
        if self.lig_dict is None or lig not in self.lig_dict:
            raise KeyError(f'Missing MolFormer ligand embedding for {lig}')
        ligand = self.Normalize(self.lig_dict[lig], self.repr_dict['ion_max_repr'], self.repr_dict['ion_min_repr'])
        return ligand.astype(np.float32)

    def _read_ligand_smiles(self, path):
        smiles = {}
        if not path or not os.path.exists(path):
            return smiles
        with open(path, errors='ignore') as f:
            for line in f:
                parts = line.strip().split(maxsplit=1)
                if len(parts) == 2:
                    smiles[parts[0]] = parts[1]
        return smiles

    def collate_fn(self, batch):
        names, ligs = zip(*[sample[:2] for sample in batch])
        features, ligands, xyzs = zip(*[sample[2:5] for sample in batch])
        pose_feats = None
        cons_feats = None

        for item_idx, item in enumerate(batch[0][5:]):
            values = [sample[5 + item_idx] for sample in batch]
            first = values[0]
            last_dim = int(first.shape[-1])
            if last_dim == self.pose_geom_dim and pose_feats is None:
                pose_feats = values
            elif last_dim == self.conservation_dim and cons_feats is None:
                cons_feats = values
            else:
                raise ValueError(f'Unexpected optional feature shape in batch: {first.shape}')

        maxlen = max(f.shape[0] for f in features)
        batch_feat, batch_xyz, batch_mask = [], [], []
        batch_pose = [] if pose_feats is not None else None
        batch_cons = [] if cons_feats is not None else None
        batch_ligand = torch.tensor(np.stack(ligands), dtype=torch.float)
        for i in range(len(batch)):
            n = features[i].shape[0]
            batch_feat.append(self._padding(features[i], maxlen))
            batch_xyz.append(self._padding(xyzs[i], maxlen))
            mask = np.zeros(maxlen, dtype=np.int64)
            mask[:n] = 1
            batch_mask.append(torch.tensor(mask, dtype=torch.long))

            if pose_feats is not None:
                pose_pad = np.zeros((maxlen, self.pose_geom_dim), dtype=np.float32)
                if pose_feats[i] is not None:
                    pose_pad[:n] = pose_feats[i][:n]
                pose_pad = pose_pad * mask[:, None].astype(np.float32)
                batch_pose.append(torch.tensor(pose_pad, dtype=torch.float))
            if cons_feats is not None:
                cons_pad = np.zeros((maxlen, self.conservation_dim), dtype=np.float32)
                if cons_feats[i] is not None:
                    cons_pad[:n] = cons_feats[i][:n]
                cons_pad = cons_pad * mask[:, None].astype(np.float32)
                batch_cons.append(torch.tensor(cons_pad, dtype=torch.float))

        output = [
            names,
            ligs,
            torch.stack(batch_feat),
            batch_ligand,
            torch.stack(batch_xyz),
        ]
        if batch_pose is not None:
            output.append(torch.stack(batch_pose))
        if batch_cons is not None:
            output.append(torch.stack(batch_cons))
        output.append(torch.stack(batch_mask))
        return tuple(output)

    def _padding(self, arr, maxlen=1500):
        padded = np.zeros((maxlen, *arr.shape[1:]), dtype=np.float32)
        padded[:arr.shape[0]] = arr
        return torch.tensor(padded, dtype=torch.float)

    def Normalize(self, arr, max_value, min_value):
        scalar = max_value - min_value
        scalar[scalar == 0] = 1
        return (arr - min_value) / scalar

    def NormalizeProteinLM(self, arr):
        return self.Normalize(arr, self.repr_dict['protein_lm_max_repr'], self.repr_dict['protein_lm_min_repr']).astype(np.float32)
