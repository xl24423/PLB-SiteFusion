from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np


def log(msg: str) -> None:
    print(msg, flush=True)


def find_pdb(pdb_dir: Optional[Path], sample_id: str) -> Optional[Path]:
    if pdb_dir is None:
        return None
    candidates = [
        pdb_dir / f"{sample_id}.pdb",
        pdb_dir / sample_id / f"{sample_id}.pdb",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def load_residue_ca_from_pdb(pdb_file: Path) -> Tuple[np.ndarray, np.ndarray]:
    res_keys = []
    ca_xyz = []
    seen = set()
    with open(pdb_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            atom = line[12:16].strip()
            if atom != "CA":
                continue
            chain = line[21].strip()
            resseq = int(line[22:26])
            icode = line[26].strip()
            resname = line[17:20].strip()
            key = (chain, resseq, icode)
            if key in seen:
                continue
            seen.add(key)
            ca_xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            res_keys.append((chain, resseq, icode, resname))
    ca_xyz = np.asarray(ca_xyz, dtype=np.float32)
    if ca_xyz.shape[0] == 0:
        raise RuntimeError(f"no CA atoms found in {pdb_file}")
    return np.asarray(res_keys, dtype=object), ca_xyz


def load_topk_ligand_xyz_from_pdbqt(pdbqt_file: Path, top_k: int = 5) -> Sequence[np.ndarray]:
    poses = []
    cur = []
    current_model = None
    with open(pdbqt_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("MODEL"):
                if cur:
                    poses.append(np.asarray(cur, dtype=np.float32))
                    cur = []
                    if len(poses) >= top_k:
                        break
                parts = line.split()
                current_model = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None
                continue
            if line.startswith("ENDMDL"):
                if cur:
                    poses.append(np.asarray(cur, dtype=np.float32))
                    cur = []
                    if len(poses) >= top_k:
                        break
                current_model = None
                continue
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            if current_model is not None and current_model > top_k:
                continue
            try:
                cur.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            except ValueError:
                parts = line.split()
                if len(parts) >= 8:
                    cur.append([float(parts[5]), float(parts[6]), float(parts[7])])
    if cur and len(poses) < top_k:
        poses.append(np.asarray(cur, dtype=np.float32))
    poses = [p for p in poses if p.ndim == 2 and p.shape[1] == 3 and p.shape[0] > 0]
    if not poses:
        raise RuntimeError(f"no ligand atoms found in {pdbqt_file}")
    return poses[:top_k]


def choose_ligand_pdbqt(sample_dir: Path, sample_id: str) -> Path:
    candidates = [
        sample_dir / f"{sample_id}_out.pdbqt",
        sample_dir / f"{sample_id}.pdbqt",
    ]
    candidates.extend(sorted(sample_dir.glob("*.pdbqt")))
    seen = set()
    for path in candidates:
        if path in seen:
            continue
        seen.add(path)
        if path.exists():
            return path
    raise FileNotFoundError(f"no pdbqt found in {sample_dir}")


def make_pose5(ca_xyz: np.ndarray, poses_xyz: Sequence[np.ndarray]) -> np.ndarray:
    ca_xyz = np.asarray(ca_xyz, dtype=np.float32)
    min_dists = []
    contacts4, contacts6, contacts8 = [], [], []
    for lig_xyz in poses_xyz:
        d = np.linalg.norm(ca_xyz[:, None, :] - lig_xyz[None, :, :], axis=-1)
        min_dist = d.min(axis=1)
        min_dists.append(min_dist)
        contacts4.append((min_dist <= 4.0).astype(np.float32))
        contacts6.append((min_dist <= 6.0).astype(np.float32))
        contacts8.append((min_dist <= 8.0).astype(np.float32))

    min_dists = np.stack(min_dists, axis=0)
    contacts4 = np.stack(contacts4, axis=0)
    contacts6 = np.stack(contacts6, axis=0)
    contacts8 = np.stack(contacts8, axis=0)
    return np.stack([
        min_dists.min(axis=0),
        min_dists.mean(axis=0),
        contacts4.max(axis=0),
        contacts6.max(axis=0),
        contacts8.max(axis=0),
    ], axis=-1).astype(np.float32)


def make_per_pose_geom6(ca_xyz: np.ndarray, poses_xyz: Sequence[np.ndarray], top_k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return per-pose residue-ligand geometry [N, K, 6].

    Layout per pose:
        0 min CA-ligand distance
        1 mean CA-ligand distance
        2 contact <= 4A
        3 contact <= 6A
        4 ligand atom contact count <= 4A, normalized by 16
        5 ligand atom contact count <= 6A, normalized by 32
    Distances are normalized with log1p(d) / log1p(30), matching the model-side
    pose normalization scale.
    """
    ca_xyz = np.asarray(ca_xyz, dtype=np.float32)
    n_res = ca_xyz.shape[0]
    out = np.zeros((n_res, top_k, 6), dtype=np.float32)
    available = np.zeros((top_k,), dtype=np.float32)

    for k, lig_xyz in enumerate(poses_xyz[:top_k]):
        if lig_xyz.ndim != 2 or lig_xyz.shape[1] != 3 or lig_xyz.shape[0] == 0:
            continue
        d = np.linalg.norm(ca_xyz[:, None, :] - lig_xyz[None, :, :], axis=-1)
        min_dist = np.clip(d.min(axis=1), 0.0, 30.0)
        mean_dist = np.clip(d.mean(axis=1), 0.0, 30.0)
        contact4 = (min_dist <= 4.0).astype(np.float32)
        contact6 = (min_dist <= 6.0).astype(np.float32)
        atom_count4 = (d <= 4.0).sum(axis=1).astype(np.float32)
        atom_count6 = (d <= 6.0).sum(axis=1).astype(np.float32)

        out[:, k, 0] = np.log1p(min_dist) / np.log1p(30.0)
        out[:, k, 1] = np.log1p(mean_dist) / np.log1p(30.0)
        out[:, k, 2] = contact4
        out[:, k, 3] = contact6
        out[:, k, 4] = np.clip(atom_count4 / 16.0, 0.0, 1.0)
        out[:, k, 5] = np.clip(atom_count6 / 32.0, 0.0, 1.0)
        available[k] = 1.0

    out[~np.isfinite(out)] = 0.0
    return out.astype(np.float32), available.astype(np.float32)


def load_npz(path: Path) -> dict:
    data = np.load(path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def extract_ca(existing: dict, pdb_dir: Optional[Path], sample_id: str) -> Tuple[np.ndarray, np.ndarray]:
    if "ca_xyz" in existing:
        ca_xyz = np.asarray(existing["ca_xyz"], dtype=np.float32)
        res_keys = existing.get("res_keys", np.asarray([], dtype=object))
        if ca_xyz.ndim == 2 and ca_xyz.shape[1] == 3 and ca_xyz.shape[0] > 0:
            return np.asarray(res_keys, dtype=object), ca_xyz
    pdb_path = find_pdb(pdb_dir, sample_id)
    if pdb_path is None:
        raise FileNotFoundError(f"ca_xyz not in npz and PDB not found for {sample_id}; pass --pdb_dir")
    return load_residue_ca_from_pdb(pdb_path)


def get_existing_pose5(existing: dict) -> Optional[np.ndarray]:
    for key in ["pose_geom_feat", "residue_geom_feat"]:
        if key in existing:
            arr = np.asarray(existing[key], dtype=np.float32)
            if arr.ndim == 2 and arr.shape[1] >= 5:
                return arr[:, :5].astype(np.float32)
    return None


def update_sample(
    split: str,
    sample_dir: Path,
    pdb_dir: Optional[Path],
    top_k_pose: int,
    force: bool,
    dry_run: bool,
    backup: bool,
    remove_20d_keys: bool,
) -> str:
    sample_id = sample_dir.name
    posefeat_path = sample_dir / f"{sample_id}_posefeat.npz"
    existing = load_npz(posefeat_path) if posefeat_path.exists() else {}
    pose5 = get_existing_pose5(existing)

    if pose5 is not None and not force:
        source = "existing"
        if "ca_xyz" in existing:
            ca_xyz = np.asarray(existing["ca_xyz"], dtype=np.float32)
            res_keys = existing.get("res_keys", np.asarray([], dtype=object))
        else:
            res_keys, ca_xyz = extract_ca(existing, pdb_dir, sample_id)
    else:
        res_keys, ca_xyz = extract_ca(existing, pdb_dir, sample_id)
        pdbqt_path = choose_ligand_pdbqt(sample_dir, sample_id)
        poses = load_topk_ligand_xyz_from_pdbqt(pdbqt_path, top_k=top_k_pose)
        pose5 = make_pose5(ca_xyz, poses)
        source = f"recomputed:{pdbqt_path.name}"

    if dry_run:
        return f"dry_run_ok source={source} shape={pose5.shape}"

    if backup and posefeat_path.exists():
        bak = posefeat_path.with_suffix(".npz.pose5.bak")
        if not bak.exists():
            shutil.copy2(posefeat_path, bak)

    save_dict = dict(existing)
    save_dict["pose_geom_feat"] = pose5.astype(np.float32)
    save_dict["residue_geom_feat"] = pose5.astype(np.float32)
    save_dict["pose_geom_dim"] = np.asarray([5], dtype=np.int64)
    save_dict["pose_geom_source"] = np.asarray([source], dtype=object)
    if "ca_xyz" not in save_dict:
        save_dict["ca_xyz"] = ca_xyz.astype(np.float32)
    if "res_keys" not in save_dict:
        save_dict["res_keys"] = np.asarray(res_keys, dtype=object)

    if remove_20d_keys:
        for key in [
            "pose_geom_feat_raw20",
            "enhanced_pose_dim",
            "enhanced_pose_source_pdbqt",
            "pose5_source",
            "interaction_geom_feat_v1",
            "interaction_geom_feat_v1_dim",
            "interaction_geom_feat_v1_names",
            "interaction_geom_feat_v1_source",
            "interaction_geom_feat_v1_res_keys",
            "pose_per_pose_geom_feat",
            "pose_per_pose_geom_dim",
            "pose_per_pose_top_k",
            "pose_per_pose_available",
            "pose_per_pose_geom_names",
            "pose_per_pose_geom_source",
            "pose_selector_weights",
            "pose_selector_feat",
            "pose_per_pose_raw_geom_feat",
        ]:
            save_dict.pop(key, None)

    np.savez_compressed(posefeat_path, **save_dict)
    return f"ok source={source} shape={pose5.shape}"


def iter_sample_dirs(pose_root: Path, splits: Sequence[str]) -> Iterable[Tuple[str, Path]]:
    direct = [p for p in pose_root.iterdir() if p.is_dir()] if pose_root.exists() else []
    if direct and any((p / f"{p.name}_out.pdbqt").exists() or (p / f"{p.name}_posefeat.npz").exists() for p in direct):
        for sample_dir in sorted(direct):
            yield ".", sample_dir
        return

    for split in splits:
        split_dir = pose_root / split
        if not split_dir.exists():
            log(f"[SKIP_SPLIT] {split} not found: {split_dir}")
            continue
        for sample_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            yield split, sample_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Restore clean Pose-5 fields in existing posefeat.npz files.")
    ap.add_argument("--pose_root", required=True)
    ap.add_argument("--pdb_dir", default=None)
    ap.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    ap.add_argument("--top_k_pose", type=int, default=5)
    ap.add_argument("--max_samples", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="Recompute Pose-5 from pdbqt even if clean Pose-5 exists.")
    ap.add_argument("--no_backup", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--keep_20d_keys", action="store_true", help="Do not delete raw/failed pose metadata keys.")
    args = ap.parse_args()

    pose_root = Path(args.pose_root)
    pdb_dir = Path(args.pdb_dir) if args.pdb_dir else None

    log("=" * 80)
    log("restore clean Pose-5 fields in existing posefeat.npz; no docking")
    log(f"pose_root={pose_root}")
    log(f"pdb_dir={pdb_dir}")
    log(f"splits={args.splits}")
    log(f"top_k_pose={args.top_k_pose} force={args.force} dry_run={args.dry_run}")
    log("=" * 80)

    stats = {}
    n_seen = 0
    for split, sample_dir in iter_sample_dirs(pose_root, args.splits):
        if args.max_samples > 0 and n_seen >= args.max_samples:
            break
        n_seen += 1
        try:
            msg = update_sample(
                split=split,
                sample_dir=sample_dir,
                pdb_dir=pdb_dir,
                top_k_pose=args.top_k_pose,
                force=args.force,
                dry_run=args.dry_run,
                backup=not args.no_backup,
                remove_20d_keys=not args.keep_20d_keys,
            )
            key = msg.split()[0]
            stats[key] = stats.get(key, 0) + 1
            log(f"[{key.upper()}] split={split} sample={sample_dir.name} {msg}")
        except Exception as exc:
            stats["fail"] = stats.get("fail", 0) + 1
            log(f"[FAIL] split={split} sample={sample_dir.name} reason={repr(exc)}")

    log("=" * 80)
    log(f"stats={stats}")
    log("=" * 80)


if __name__ == "__main__":
    main()
