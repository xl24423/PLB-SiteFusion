"""Unified dataset, feature loaders, and sequence/label helpers for PLB-SiteFusion."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import Dataset

from .config import nn_config

try:
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.warning")
except Exception:
    pass

METAL_ELEMENTS = {
    "LI", "NA", "K", "RB", "CS", "BE", "MG", "CA", "SR", "BA",
    "SC", "TI", "V", "CR", "MN", "FE", "CO", "NI", "CU", "ZN",
    "Y", "ZR", "MO", "RU", "RH", "PD", "AG", "CD", "W", "PT", "AU", "HG",
    "AL", "GA", "IN", "SN", "PB",
}
ALKALI_ALKALINE_ELEMENTS = {"LI", "NA", "K", "RB", "CS", "BE", "MG", "CA", "SR", "BA"}
TRANSITION_METAL_ELEMENTS = {
    "SC", "TI", "V", "CR", "MN", "FE", "CO", "NI", "CU", "ZN",
    "Y", "ZR", "MO", "RU", "RH", "PD", "AG", "CD", "W", "PT", "AU", "HG",
}
HALIDE_ELEMENTS = {"F", "CL", "BR", "I"}
ELEMENT_SYMBOLS = METAL_ELEMENTS | HALIDE_ELEMENTS | {"B", "C", "N", "O", "P", "S", "SE"}


def normalize(arr: np.ndarray, max_value: np.ndarray, min_value: np.ndarray) -> np.ndarray:
    scale = max_value - min_value
    scale = np.where(scale == 0, 1, scale)
    return (arr - min_value) / scale


def read_data_list(path: str, skew: int = 0) -> list[tuple[str, str]]:
    default_lig = Path(path).stem
    out = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
    for idx in range(0, len(lines), 2 + skew):
        header = lines[idx].replace(">", "").strip()
        if not header:
            continue
        parts = header.split()
        if len(parts) >= 2:
            out.append((parts[0], parts[1]))
        else:
            lig = default_lig if default_lig not in {"train", "validation", "valid", "test", "protein"} else parts[0]
            out.append((parts[0], lig))
    return out


def read_label_and_seq(path: str, skew: int = 1) -> tuple[dict, dict]:
    default_lig = Path(path).stem
    label_dict, seq_dict = {}, {}
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
    for idx in range(0, len(lines), 2 + skew):
        if idx + 1 + skew >= len(lines):
            break
        parts = lines[idx].replace(">", "").strip().split()
        if not parts:
            continue
        pid = parts[0]
        lig = parts[1] if len(parts) >= 2 else default_lig
        seq_dict[(pid, lig)] = lines[idx + 1].strip()
        label_dict[(pid, lig)] = lines[idx + 1 + skew].strip()
    return label_dict, seq_dict


def read_ligand_smiles(path: str | None) -> dict[str, str]:
    smiles = {}
    if not path or not os.path.exists(path):
        return smiles
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            if len(parts) == 2:
                smiles[parts[0]] = parts[1]
    return smiles


def _single_atom_element(lig: str, smiles: str | None) -> str | None:
    if smiles:
        try:
            from rdkit import Chem

            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                heavy = [a for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
                return heavy[0].GetSymbol().upper() if len(heavy) == 1 else None
        except Exception:
            pass
    lig_key = "".join(ch for ch in str(lig).upper() if ch.isalpha())
    if lig_key in ELEMENT_SYMBOLS:
        return lig_key
    if len(lig_key) > 1 and lig_key[:2] in ELEMENT_SYMBOLS:
        return lig_key[:2]
    if len(lig_key) > 0 and lig_key[:1] in ELEMENT_SYMBOLS:
        return lig_key[:1]
    return None


def build_ion_coordination_features(seq: str, xyz: np.ndarray, lig: str, smiles: str | None, n_res: int, dim: int = 18, radius: float = 8.0) -> np.ndarray:
    out = np.zeros((n_res, dim), dtype=np.float32)
    element = _single_atom_element(lig, smiles)
    if element is None:
        return out

    residues = np.asarray(list((seq or "").strip().upper()[:n_res].ljust(n_res, "X")))
    is_metal = float(element in METAL_ELEMENTS)
    is_alkaline = float(element in ALKALI_ALKALINE_ELEMENTS)
    is_transition = float(element in TRANSITION_METAL_ELEMENTS)
    is_halide = float(element in HALIDE_ELEMENTS)

    acidic = np.isin(residues, ["D", "E"]).astype(np.float32)
    his = (residues == "H").astype(np.float32)
    cys = (residues == "C").astype(np.float32)
    polar = np.isin(residues, ["S", "T", "Y", "N", "Q"]).astype(np.float32)
    basic = np.isin(residues, ["K", "R"]).astype(np.float32)
    aromatic = np.isin(residues, ["F", "Y", "W"]).astype(np.float32)
    coord = np.isin(residues, ["H", "C", "D", "E"]).astype(np.float32)

    points = xyz[:, 1, :].astype(np.float32)
    valid = np.isfinite(points).all(axis=1) & (np.abs(points).sum(axis=1) > 0)
    points[~valid] = points[valid].mean(axis=0) if valid.any() else np.zeros(3, dtype=np.float32)
    dist = np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(axis=-1))
    neigh = ((dist <= float(radius)) & (dist > 1e-6) & valid[:, None] & valid[None, :]).astype(np.float32)

    local_coord = np.clip(neigh @ coord / 6.0, 0.0, 1.0)
    local_acidic = np.clip(neigh @ acidic / 6.0, 0.0, 1.0)
    local_his_cys = np.clip(neigh @ (his + cys) / 4.0, 0.0, 1.0)
    local_polar = np.clip(neigh @ polar / 8.0, 0.0, 1.0)
    local_density = np.clip(neigh.sum(axis=1) / 24.0, 0.0, 1.0)

    ligand_prior = np.clip(
        is_transition * np.clip(coord + 0.5 * polar + local_coord, 0.0, 1.0)
        + is_alkaline * np.clip(acidic + 0.5 * polar + local_acidic, 0.0, 1.0)
        + is_halide * np.clip(basic + 0.5 * polar + 0.25 * aromatic, 0.0, 1.0)
        + (1.0 - max(is_metal, is_halide)) * np.clip(coord + polar, 0.0, 1.0),
        0.0,
        1.0,
    ).astype(np.float32)

    feat = np.stack([
        np.ones(n_res, dtype=np.float32),
        np.full(n_res, is_metal, dtype=np.float32),
        np.full(n_res, is_alkaline, dtype=np.float32),
        np.full(n_res, is_transition, dtype=np.float32),
        np.full(n_res, is_halide, dtype=np.float32),
        acidic, his, cys, polar, basic, aromatic, coord,
        local_coord, local_acidic, local_his_cys, local_polar,
        1.0 - local_density, ligand_prior,
    ], axis=1).astype(np.float32)
    out[:, : min(dim, feat.shape[1])] = feat[:, : min(dim, feat.shape[1])]
    return out


def _find_first(paths: list[str]) -> str | None:
    for p in paths:
        if os.path.exists(p):
            return p
    return None


def find_pose_file(root: str | None, name: str, lig: str) -> str | None:
    if not root:
        return None
    candidates = []
    for split in ("train", "valid", "validation", "test"):
        candidates.extend([
            os.path.join(root, split, name, f"{name}_posefeat.npz"),
            os.path.join(root, split, name, f"{name}.npz"),
            os.path.join(root, split, name, f"{name}_{lig}_posefeat.npz"),
            os.path.join(root, split, name, f"{name}_{lig}.npz"),
        ])
    candidates.extend([
        os.path.join(root, name, f"{name}_posefeat.npz"),
        os.path.join(root, name, f"{name}.npz"),
        os.path.join(root, f"{name}_posefeat.npz"),
        os.path.join(root, f"{name}.npz"),
        os.path.join(root, f"{name}_{lig}_posefeat.npz"),
        os.path.join(root, f"{name}_{lig}.npz"),
    ])
    return _find_first(candidates)


def find_conservation_file(root: str | None, name: str) -> str | None:
    if not root:
        return None
    candidates = []
    for split in ("train", "valid", "validation", "test"):
        candidates.extend([
            os.path.join(root, split, name, f"{name}_consfeat.npz"),
            os.path.join(root, split, name, f"{name}.npz"),
            os.path.join(root, split, f"{name}_consfeat.npz"),
            os.path.join(root, split, f"{name}.npz"),
        ])
    candidates.extend([
        os.path.join(root, name, f"{name}_consfeat.npz"),
        os.path.join(root, name, f"{name}.npz"),
        os.path.join(root, f"{name}_consfeat.npz"),
        os.path.join(root, f"{name}.npz"),
    ])
    return _find_first(candidates)


def load_conservation_feat(root: str | None, name: str, n_res: int, dim: int = 8) -> np.ndarray:
    out = np.zeros((n_res, dim), dtype=np.float32)
    path = find_conservation_file(root, name)
    if path is None:
        return out
    with np.load(path, allow_pickle=True) as obj:
        if "conservation_feat" not in obj.files:
            return out
        arr = np.asarray(obj["conservation_feat"], dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != n_res or arr.shape[-1] < dim:
        raise ValueError(f"Bad conservation_feat for {name}: got {arr.shape}, expected ({n_res}, >= {dim}); path={path}")
    out[:] = arr[:, :dim]
    out[~np.isfinite(out)] = 0.0
    return out


def load_pose_sidecar(root: str | None, name: str, lig: str, n_res: int, pose_dim: int = 80) -> np.ndarray:
    """Return unified [N, 80] docking sidecar: 0:6 geom, 6:78 chem, 78 geom_flag, 79 chem_flag."""
    out = np.zeros((n_res, pose_dim), dtype=np.float32)
    path = find_pose_file(root, name, lig)
    if path is None:
        return out

    geom = np.zeros((n_res, 6), dtype=np.float32)
    chem = np.zeros((n_res, 72), dtype=np.float32)
    geom_avail, chem_avail = False, False

    with np.load(path, allow_pickle=True) as obj:
        # 1. Geometry block (5D -> padded & normalized to 6D)
        raw_geom = None
        for key in ("pose_geom_feat", "residue_geom_feat", "pose_feat", "feat", "x"):
            if key in obj.files and np.asarray(obj[key]).ndim == 2:
                raw_geom = np.asarray(obj[key], dtype=np.float32)
                break
        if raw_geom is not None:
            if raw_geom.shape[-1] not in (5, 6, pose_dim):
                raise ValueError(f"Bad pose_geom_feat dim for {name} {lig}: {raw_geom.shape}; path={path}")
            m = min(n_res, raw_geom.shape[0])
            if raw_geom.shape[-1] == pose_dim:
                geom[:m] = raw_geom[:m, :6]
            else:
                geom[:m, : min(6, raw_geom.shape[-1])] = raw_geom[:m, : min(6, raw_geom.shape[-1])]
                pose5 = geom[:, :5]
                valid = np.abs(pose5).sum(axis=-1) > 0
                norm_g = np.zeros_like(geom)
                if valid.any():
                    norm_g[:, :2] = np.log1p(np.clip(pose5[:, :2], 0.0, 30.0)) / np.log1p(30.0)
                    norm_g[:, 2:5] = (pose5[:, 2:5] > 0.5).astype(np.float32)
                    norm_g[:, 5] = (geom[:, 5] > 0.5).astype(np.float32) if raw_geom.shape[-1] >= 6 else valid.astype(np.float32)
                    norm_g[~valid] = 0.0
                geom = norm_g
            geom_avail = bool(np.abs(geom).sum() > 0)

        # 2. Interaction chemistry block (72D; supports both clean and legacy _v2 key names)
        chem_key = "interaction_chem_feat" if "interaction_chem_feat" in obj.files else (
            "interaction_chem_feat_v2" if "interaction_chem_feat_v2" in obj.files else None
        )
        if chem_key is not None:
            raw_chem = np.asarray(obj[chem_key], dtype=np.float32)
            if raw_chem.ndim != 2:
                raise ValueError(f"Bad {chem_key} for {name} {lig}: {raw_chem.shape}; path={path}")
            m = min(n_res, raw_chem.shape[0])
            w = min(72, raw_chem.shape[-1])
            chem[:m, :w] = raw_chem[:m, :w]

            dist_idx = []
            names_key = "interaction_chem_names" if "interaction_chem_names" in obj.files else (
                "interaction_chem_feat_v2_names" if "interaction_chem_feat_v2_names" in obj.files else None
            )
            if names_key is not None:
                names = [str(x) for x in np.asarray(obj[names_key], dtype=object).reshape(-1)]
                dist_idx = [i for i, fn in enumerate(names[:w]) if "dist" in fn]
            if not dist_idx:
                for base in range(0, min(48, w), 4):
                    dist_idx.extend([base, base + 1])
                for base in range(48, w, 3):
                    dist_idx.extend([base, base + 1])
                dist_idx = [i for i in dist_idx if i < w]
            if dist_idx:
                chem[:, dist_idx] = np.log1p(np.clip(chem[:, dist_idx], 0.0, 30.0)) / np.log1p(30.0)
            if "interaction_chem_available" in obj.files:
                chem_avail = bool(np.asarray(obj["interaction_chem_available"]).item())
            else:
                chem_avail = bool(np.abs(chem).sum() > 0)

    out[:, :6] = geom
    out[:, 6:78] = chem
    out[:, 78] = float(geom_avail)
    out[:, 79] = float(chem_avail)
    return out


def _pad(arr: np.ndarray, maxlen: int) -> torch.Tensor:
    padded = np.zeros((maxlen, *arr.shape[1:]), dtype=np.float32)
    padded[: arr.shape[0]] = arr
    return torch.tensor(padded, dtype=torch.float32)


class BindingDataset(Dataset):
    """Training / evaluation dataset for PLB-SiteFusion."""

    def __init__(self, name_list, proj_dir, lig_dict, true_file, pose_geom_dir=None, pose_geom_dim=80, conservation_dir=None, conservation_dim=8):
        self.label_dict, self.seq_dict = read_label_and_seq(true_file, skew=1)
        self.name_list = name_list if name_list is not None else list(self.label_dict.keys())
        self.proj_dir = proj_dir
        self.lig_dict = lig_dict
        self.pose_geom_dir = pose_geom_dir
        self.pose_geom_dim = int(pose_geom_dim)
        self.conservation_dir = conservation_dir
        self.conservation_dim = int(conservation_dim)
        self.use_dssp = bool(nn_config.get("use_dssp", True))
        self.ion_coord_dim = int(nn_config.get("ion_coord_dim", 18))
        self.ion_coord_radius = float(nn_config.get("ion_coord_radius", 8.0))
        self.pdb_class = nn_config["pdb_class"]
        self.ligand_smiles = read_ligand_smiles(nn_config.get("ligand_smiles_file"))

    def __len__(self) -> int:
        return len(self.name_list)

    def _protein_lm_file(self, name: str) -> str:
        lm_name = nn_config.get("protein_lm_name", "ankh")
        for candidate in (
            os.path.join(nn_config.get("protein_lm_dir", ""), f"{name}.npy"),
            os.path.join(self.proj_dir, lm_name, f"{name}.npy"),
        ):
            if candidate and os.path.exists(candidate):
                return candidate
        raise FileNotFoundError(f"Missing {lm_name} feature for {name}")

    def __getitem__(self, idx: int):
        name, lig = self.name_list[idx]
        dssp_file = os.path.join(self.proj_dir, f"{self.pdb_class}_dssp", f"{name}.npy")
        xyz_file = os.path.join(self.proj_dir, f"{self.pdb_class}_pos", f"{name}.npy")
        if (self.use_dssp and not os.path.exists(dssp_file)) or not os.path.exists(xyz_file) or (name, lig) not in self.label_dict:
            return None
        try:
            dssp = normalize(np.load(dssp_file), nn_config["dssp_max_repr"], nn_config["dssp_min_repr"]) if self.use_dssp else None
            plm = normalize(np.load(self._protein_lm_file(name)), nn_config["protein_lm_max_repr"], nn_config["protein_lm_min_repr"]).astype(np.float32)
            xyz = np.load(xyz_file)
            if self.lig_dict is None or lig not in self.lig_dict:
                raise KeyError(f"Missing MolFormer embedding for {lig}")
            ligand = normalize(self.lig_dict[lig], nn_config["ion_max_repr"], nn_config["ion_min_repr"]).astype(np.float32)
        except Exception as exc:
            print(f"[SKIP_LOAD_ERROR] {name} {lig}: {exc}", flush=True)
            return None

        if self.use_dssp and dssp.shape[0] != plm.shape[0]:
            return None
        feat = np.concatenate([dssp, plm], axis=1).astype(np.float32) if self.use_dssp else plm
        ion_coord = build_ion_coordination_features(
            self.seq_dict.get((name, lig), ""), xyz, lig, self.ligand_smiles.get(lig),
            feat.shape[0], dim=self.ion_coord_dim, radius=self.ion_coord_radius,
        )
        feat = np.concatenate([feat, ion_coord], axis=1).astype(np.float32)
        y_true = np.asarray(list(self.label_dict[(name, lig)]), dtype=int)
        if xyz.shape[0] != feat.shape[0] or y_true.shape[0] != feat.shape[0]:
            return None

        pose_feat = load_pose_sidecar(self.pose_geom_dir, name, lig, feat.shape[0], self.pose_geom_dim) if self.pose_geom_dir else None
        cons_feat = load_conservation_feat(self.conservation_dir, name, feat.shape[0], self.conservation_dim)
        items = [feat, ligand, xyz]
        if pose_feat is not None:
            items.append(pose_feat)
        items.extend([cons_feat, y_true])
        return tuple(items)

    def collate_fn(self, batch):
        batch = [x for x in batch if x is not None]
        if not batch:
            return None
        feats, ligs, xyzs = zip(*[s[:3] for s in batch])
        y_trues = [s[-1] for s in batch]
        has_pose = len(batch[0]) == 6
        pose_list = [s[3] for s in batch] if has_pose else None
        cons_list = [s[-2] for s in batch]

        maxlen = max(f.shape[0] for f in feats)
        b_feat, b_xyz, b_mask, b_y, b_cons = [], [], [], [], []
        b_pose = [] if has_pose else None
        for i in range(len(batch)):
            n = feats[i].shape[0]
            mask = np.zeros(maxlen, dtype=np.int64)
            mask[:n] = 1
            b_feat.append(_pad(feats[i], maxlen))
            b_xyz.append(_pad(xyzs[i], maxlen))
            b_mask.append(torch.tensor(mask, dtype=torch.long))
            y = np.zeros(maxlen, dtype=np.float32)
            y[: n] = y_trues[i]
            b_y.append(torch.tensor(y, dtype=torch.float32))
            if has_pose:
                p = np.zeros((maxlen, self.pose_geom_dim), dtype=np.float32)
                p[:n] = pose_list[i][:n]
                b_pose.append(torch.tensor(p * mask[:, None], dtype=torch.float32))
            c = np.zeros((maxlen, self.conservation_dim), dtype=np.float32)
            c[:n] = cons_list[i][:n]
            b_cons.append(torch.tensor(c * mask[:, None], dtype=torch.float32))

        out = [torch.stack(b_feat), torch.tensor(np.stack(ligs), dtype=torch.float32), torch.stack(b_xyz)]
        if has_pose:
            out.append(torch.stack(b_pose))
        out.extend([torch.stack(b_cons), torch.stack(b_mask), torch.stack(b_y)])
        return tuple(out)


class InferenceDataset(Dataset):
    """Unlabeled inference dataset for predicting binding sites on new inputs."""

    def __init__(self, name_list, proj_dir, lig_dict, repr_dict, seq_dict=None, pose_geom_dir=None, conservation_dir=None):
        self.name_list = name_list
        self.proj_dir = proj_dir
        self.lig_dict = lig_dict
        self.repr_dict = repr_dict
        self.seq_dict = seq_dict or {}
        self.use_dssp = bool(nn_config.get("use_dssp", True))
        self.ion_coord_dim = int(nn_config.get("ion_coord_dim", 18))
        self.ion_coord_radius = float(nn_config.get("ion_coord_radius", 8.0))
        self.ligand_smiles = read_ligand_smiles(os.path.join(proj_dir, "smiles.txt"))
        self.pose_geom_dir = pose_geom_dir or os.path.join(proj_dir, "pose")
        if not os.path.exists(self.pose_geom_dir):
            self.pose_geom_dir = None
        self.pose_geom_dim = int(nn_config.get("pose_geom_dim", 80))
        self.conservation_dir = conservation_dir or os.path.join(proj_dir, "conservation_reweight")
        self.conservation_dim = int(nn_config.get("conservation_dim", 8))

    def __len__(self) -> int:
        return len(self.name_list)

    def __getitem__(self, idx: int):
        name, lig = self.name_list[idx]
        dssp = normalize(np.load(os.path.join(self.proj_dir, "dssp", f"{name}.npy")), self.repr_dict["dssp_max_repr"], self.repr_dict["dssp_min_repr"]) if self.use_dssp else None
        lm_name = nn_config.get("protein_lm_name", "ankh")
        plm = normalize(np.load(os.path.join(self.proj_dir, lm_name, f"{name}.npy")), self.repr_dict["protein_lm_max_repr"], self.repr_dict["protein_lm_min_repr"]).astype(np.float32)
        feat = np.concatenate([dssp, plm], axis=1).astype(np.float32) if self.use_dssp else plm
        xyz = np.load(os.path.join(self.proj_dir, "pos", f"{name}.npy"))
        seq = self.seq_dict.get(name) or self.seq_dict.get((name, lig), "")
        ion_coord = build_ion_coordination_features(seq, xyz, lig, self.ligand_smiles.get(lig), feat.shape[0], dim=self.ion_coord_dim, radius=self.ion_coord_radius)
        feat = np.concatenate([feat, ion_coord], axis=1).astype(np.float32)
        ligand = normalize(self.lig_dict[lig], self.repr_dict["ion_max_repr"], self.repr_dict["ion_min_repr"]).astype(np.float32)
        pose_feat = load_pose_sidecar(self.pose_geom_dir, name, lig, feat.shape[0], self.pose_geom_dim) if self.pose_geom_dir else np.zeros((feat.shape[0], self.pose_geom_dim), dtype=np.float32)
        cons_feat = load_conservation_feat(self.conservation_dir, name, feat.shape[0], self.conservation_dim)
        return name, lig, feat, ligand, xyz, pose_feat, cons_feat

    def collate_fn(self, batch):
        names, ligs, feats, ligands, xyzs, poses, cons = zip(*batch)
        maxlen = max(f.shape[0] for f in feats)
        b_feat, b_xyz, b_pose, b_cons, b_mask = [], [], [], [], []
        for i in range(len(batch)):
            n = feats[i].shape[0]
            mask = np.zeros(maxlen, dtype=np.int64)
            mask[:n] = 1
            b_feat.append(_pad(feats[i], maxlen))
            b_xyz.append(_pad(xyzs[i], maxlen))
            b_pose.append(_pad(poses[i], maxlen) * torch.tensor(mask[:, None], dtype=torch.float32))
            b_cons.append(_pad(cons[i], maxlen) * torch.tensor(mask[:, None], dtype=torch.float32))
            b_mask.append(torch.tensor(mask, dtype=torch.long))
        return (
            names, ligs, torch.stack(b_feat), torch.tensor(np.stack(ligands), dtype=torch.float32),
            torch.stack(b_xyz), torch.stack(b_pose), torch.stack(b_cons), torch.stack(b_mask),
        )


def cal_eval(y_true, y_score, threshold: float = 0.35) -> dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    pred = (s > float(threshold)).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "Rec": float(recall_score(y, pred, zero_division=0)),
        "SPE": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "Acc": float(accuracy_score(y, pred)),
        "Pre": float(precision_score(y, pred, zero_division=0)),
        "F1": float(f1_score(y, pred, zero_division=0)),
        "MCC": float(matthews_corrcoef(y, pred)),
        "AUC": float(roc_auc_score(y, s)) if np.unique(y).size >= 2 else float("nan"),
        "AUPR": float(average_precision_score(y, s)) if y.sum() > 0 else float("nan"),
    }


readData = BindingDataset
LoadData = InferenceDataset
