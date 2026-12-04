"""Docking pose geometry (5D) + atom-type interaction chemistry (72D) + optional blind Vina docking."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

BACKBONE_ATOMS = {"N", "CA", "C", "O", "OXT"}
LIGAND_CATS = ["all", "O", "N", "S", "P", "halogen", "metal", "C", "acceptor", "donor", "hydrophobe", "aromatic"]
PAIR_SPECS = [
    ("acidic_O", "metal", 3.5, "acidicO_ligMetal"),
    ("his_N", "metal", 3.5, "hisN_ligMetal"),
    ("cys_S", "metal", 3.5, "cysS_ligMetal"),
    ("O", "metal", 3.5, "protO_ligMetal"),
    ("donor", "acceptor", 3.5, "protDonor_ligAcceptor"),
    ("acceptor", "donor", 3.5, "protAcceptor_ligDonor"),
    ("hydrophobe", "hydrophobe", 4.5, "protHydrophobe_ligHydrophobe"),
    ("basic_N", "O", 4.5, "protBasicN_ligO"),
]
PROTEIN_CATS = ["all", "side", "O", "N", "S", "acidic_O", "his_N", "cys_S", "donor", "acceptor", "hydrophobe", "basic_N", "aromatic"]


def _build_chem_names() -> np.ndarray:
    names = []
    for cat in LIGAND_CATS:
        names.extend([f"lig_{cat}_min_dist_min", f"lig_{cat}_min_dist_mean", f"lig_{cat}_contact3p5_freq", f"lig_{cat}_contact6p0_freq"])
    for _, _, _, pname in PAIR_SPECS:
        names.extend([f"pair_{pname}_min_dist_min", f"pair_{pname}_min_dist_mean", f"pair_{pname}_contact_freq"])
    return np.asarray(names, dtype=str)


INTERACTION_CHEM_NAMES = _build_chem_names()


def _is_hydrogen(line: str, atom_upper: str) -> bool:
    elem = line[76:78].strip().upper() if len(line) >= 78 else ""
    return (elem == "H" or elem.startswith("D")) if elem else atom_upper.startswith("H")


def _pdb_element(line: str, atom_upper: str) -> str:
    elem = line[76:78].strip().upper() if len(line) >= 78 else ""
    if elem:
        return elem
    alpha = "".join(ch for ch in atom_upper if ch.isalpha())
    return alpha[0] if alpha else ""


def load_protein_chem_sets(pdb_file: Path):
    aromatic_res = {"PHE", "TYR", "TRP", "HIS", "HID", "HIE", "HIP"}
    hydrophobe_res = {"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "TYR", "PRO", "CYS"}
    residues: Dict[Tuple[str, int, str], dict] = {}
    order = []

    with open(pdb_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.startswith("ATOM") or line[16].strip() not in ("", "A", "1", "2", "B"):
                continue
            atom_upper = line[12:16].strip().upper()
            if _is_hydrogen(line, atom_upper):
                continue
            key = (line[21].strip(), int(line[22:26]), line[26].strip())
            resname = line[17:20].strip().upper()
            if key not in residues:
                residues[key] = {"resname": resname, "ca": None, "sets": {c: [] for c in PROTEIN_CATS}}
                order.append(key)

            xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            elem = _pdb_element(line, atom_upper)
            if atom_upper == "CA":
                residues[key]["ca"] = xyz

            cats = ["all"]
            if atom_upper not in BACKBONE_ATOMS:
                cats.append("side")
            if elem in {"O", "N", "S"}:
                cats.extend([elem, "acceptor"])
            if elem == "N" or (elem in {"O", "S"} and resname in {"SER", "THR", "TYR", "CYS", "ASN", "GLN"}):
                cats.append("donor")
            if resname in {"ASP", "GLU"} and atom_upper in {"OD1", "OD2", "OE1", "OE2"}:
                cats.append("acidic_O")
            if resname in {"HIS", "HID", "HIE", "HIP"} and atom_upper in {"ND1", "NE2"}:
                cats.extend(["his_N", "basic_N"])
            if resname in {"CYS", "CYX", "CYM"} and atom_upper == "SG":
                cats.append("cys_S")
            if (resname == "LYS" and atom_upper == "NZ") or (resname == "ARG" and atom_upper in {"NE", "NH1", "NH2"}):
                cats.append("basic_N")
            if resname in hydrophobe_res and elem == "C" and atom_upper not in BACKBONE_ATOMS:
                cats.append("hydrophobe")
            if resname in aromatic_res and atom_upper not in BACKBONE_ATOMS and elem in {"C", "N"}:
                cats.append("aromatic")
            for c in cats:
                residues[key]["sets"][c].append(xyz)

    empty = np.zeros((0, 3), dtype=np.float32)
    res_keys, ca_xyz, sets = [], [], {c: [] for c in PROTEIN_CATS}
    for key in order:
        rec = residues[key]
        if rec["ca"] is None:
            continue
        res_keys.append((key[0], str(key[1]), key[2], rec["resname"]))
        ca_xyz.append(rec["ca"])
        for c in PROTEIN_CATS:
            vals = rec["sets"][c]
            sets[c].append(np.asarray(vals, dtype=np.float32).reshape(-1, 3) if vals else empty)
    if not res_keys:
        raise RuntimeError(f"No CA residues found in {pdb_file}")
    return np.asarray(res_keys, dtype=str), sets, np.asarray(ca_xyz, dtype=np.float32)


def _pdbqt_element(atom_name: str, atom_type: str) -> str:
    t = (atom_type or "").strip().upper()
    alpha = "".join(ch for ch in (atom_name or "").strip().upper() if ch.isalpha())
    if t in {"CL", "BR"}:
        return t
    if t in {"F", "I", "P", "S", "N", "O", "C", "A"}:
        return "C" if t == "A" else t
    if len(t) >= 2 and t[:2] in {"MG", "ZN", "MN", "FE", "CU", "CO", "NI", "CA"}:
        return t[:2]
    for ch in ("O", "N", "S", "C"):
        if t.startswith(ch):
            return ch
    if alpha[:2] in {"CL", "BR", "MG", "ZN", "MN", "FE", "CU", "CO", "NI", "CA"}:
        return alpha[:2]
    return alpha[0] if alpha else ""


def _ligand_categories(atom_name: str, atom_type: str) -> List[str]:
    t = (atom_type or "").strip().upper()
    elem = _pdbqt_element(atom_name, atom_type)
    cats = ["all"]
    if elem in {"O", "N", "S", "P", "C"}:
        cats.append(elem)
    if elem in {"F", "CL", "BR", "I"}:
        cats.append("halogen")
    if elem in {"MG", "CA", "ZN", "MN", "FE", "CU", "CO", "NI", "NA", "K", "CD", "HG"}:
        cats.append("metal")
    if elem == "C" or t == "A":
        cats.append("hydrophobe")
    if t == "A":
        cats.append("aromatic")
    if t in {"OA", "NA", "SA"} or elem in {"O", "S"}:
        cats.append("acceptor")
    if elem in {"N", "O", "S"}:
        cats.append("donor")
    return list(dict.fromkeys(cats))


def load_topk_ligand_poses(pdbqt_file: Path, top_k: int = 5) -> List[Dict[str, np.ndarray]]:
    empty = np.zeros((0, 3), dtype=np.float32)

    def _finalize(cur):
        return {c: (np.asarray(cur[c], dtype=np.float32).reshape(-1, 3) if cur[c] else empty) for c in LIGAND_CATS}

    poses, cur, in_model, saw_model = [], {c: [] for c in LIGAND_CATS}, False, False
    with open(pdbqt_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("MODEL"):
                saw_model, in_model, cur = True, True, {c: [] for c in LIGAND_CATS}
                continue
            if line.startswith("ENDMDL"):
                pose = _finalize(cur)
                if pose["all"].shape[0] > 0:
                    poses.append(pose)
                cur, in_model = {c: [] for c in LIGAND_CATS}, False
                if len(poses) >= top_k:
                    break
                continue
            if not line.startswith(("ATOM", "HETATM")) or (saw_model and not in_model):
                continue
            atom_name = line[12:16].strip().upper()
            tail = line[77:].strip().split()
            atom_type = tail[-1].upper() if tail else line[76:78].strip().upper()
            if atom_name.startswith("H") or atom_type.startswith("H") or _pdbqt_element(atom_name, atom_type) == "H":
                continue
            xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            for c in _ligand_categories(atom_name, atom_type):
                cur[c].append(xyz)

    if not poses and cur["all"]:
        poses.append(_finalize(cur))
    if not poses:
        raise RuntimeError(f"No ligand atoms found in {pdbqt_file}")
    return poses[:top_k]


def make_pose5(ca_xyz: np.ndarray, poses_xyz: Sequence[np.ndarray]) -> np.ndarray:
    min_d = np.stack([np.linalg.norm(ca_xyz[:, None, :] - lig[None, :, :], axis=-1).min(axis=1) for lig in poses_xyz], axis=0)
    return np.stack([
        min_d.min(axis=0),
        min_d.mean(axis=0),
        (min_d <= 4.0).astype(np.float32).max(axis=0),
        (min_d <= 6.0).astype(np.float32).max(axis=0),
        (min_d <= 8.0).astype(np.float32).max(axis=0),
    ], axis=-1).astype(np.float32)


def _min_dist(prot_sets: Sequence[np.ndarray], lig_xyz: np.ndarray, default: float = 30.0) -> np.ndarray:
    out = np.full(len(prot_sets), default, dtype=np.float32)
    if lig_xyz.shape[0] == 0:
        return out
    for i, atoms in enumerate(prot_sets):
        if atoms.shape[0] > 0:
            out[i] = float(np.linalg.norm(atoms[:, None, :] - lig_xyz[None, :, :], axis=-1).min())
    return out


def make_interaction_chem72(protein_sets: Dict[str, List[np.ndarray]], ligand_poses: Sequence[Dict[str, np.ndarray]]) -> np.ndarray:
    feats = []
    for cat in LIGAND_CATS:
        ds = np.stack([_min_dist(protein_sets["all"], p[cat]) for p in ligand_poses], axis=0)
        feats.append(np.stack([ds.min(axis=0), ds.mean(axis=0), (ds <= 3.5).mean(axis=0), (ds <= 6.0).mean(axis=0)], axis=-1))
    for pcat, lcat, thr, _ in PAIR_SPECS:
        ds = np.stack([_min_dist(protein_sets[pcat], p[lcat]) for p in ligand_poses], axis=0)
        feats.append(np.stack([ds.min(axis=0), ds.mean(axis=0), (ds <= thr).mean(axis=0)], axis=-1))
    return np.concatenate(feats, axis=-1).astype(np.float32)


def extract_pose_and_chem(pdb_file: Path, pdbqt_file: Path, out_npz: Path, top_k: int = 5) -> None:
    res_keys, protein_sets, ca_xyz = load_protein_chem_sets(pdb_file)
    ligand_poses = load_topk_ligand_poses(pdbqt_file, top_k=top_k)
    pose5 = make_pose5(ca_xyz, [p["all"] for p in ligand_poses])
    chem72 = make_interaction_chem72(protein_sets, ligand_poses)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        pose_geom_feat=pose5,
        interaction_chem_feat=chem72,
        interaction_chem_names=INTERACTION_CHEM_NAMES,
        interaction_chem_available=np.asarray(True, dtype=np.bool_),
        ca_xyz=ca_xyz,
        res_keys=res_keys,
    )


def _find_pdb(pdb_dir: Path, sample_id: str) -> Optional[Path]:
    for c in (pdb_dir / f"{sample_id}.pdb", pdb_dir / sample_id / f"{sample_id}.pdb"):
        if c.exists():
            return c
    if "_" in sample_id:
        prot = sample_id.split("_", 1)[0]
        for c in (pdb_dir / f"{prot}.pdb", pdb_dir / prot / f"{prot}.pdb"):
            if c.exists():
                return c
    return None


def _iter_sample_dirs(pose_root: Path, splits: Sequence[str]) -> Iterable[Path]:
    direct = [p for p in sorted(pose_root.iterdir()) if p.is_dir()] if pose_root.exists() else []
    if direct and any(any(p.glob("*_out.pdbqt")) for p in direct):
        yield from direct
        return
    for split in splits:
        split_dir = pose_root / split
        if split_dir.exists():
            for p in sorted(split_dir.iterdir()):
                if p.is_dir():
                    yield p


def run_vina_docking(example_dir: Path, pdb_dir: Path, exhaustiveness: int = 16, num_modes: int = 20, padding: float = 8.0, max_box: float = 28.0, force: bool = False) -> None:
    for tool in ("obabel", "vina"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"Missing {tool}. Install with: conda install -c conda-forge openbabel vina")
    from .dataset import read_data_list, read_ligand_smiles

    pose_dir = example_dir / "pose"
    pose_dir.mkdir(parents=True, exist_ok=True)
    pairs = read_data_list(str(example_dir / "protein.fa"))
    smiles = read_ligand_smiles(str(example_dir / "smiles.txt"))

    for protein, ligand in pairs:
        pdb = pdb_dir / f"{protein}.pdb"
        if not pdb.exists() or ligand not in smiles:
            continue
        out_dir = pose_dir / protein
        out_dir.mkdir(parents=True, exist_ok=True)
        docked = out_dir / f"{protein}_out.pdbqt"
        if docked.exists() and not force:
            continue
        rec_pdbqt = out_dir / f"{protein}_receptor.pdbqt"
        lig_pdbqt = out_dir / f"{protein}_{ligand}_ligand.pdbqt"
        lig_smi = out_dir / f"{protein}_{ligand}.smi"
        lig_smi.write_text(f"{smiles[ligand]}\t{ligand}\n", encoding="utf-8")
        subprocess.run(["obabel", "-ipdb", str(pdb), "-opdbqt", "-O", str(rec_pdbqt), "-xr"], check=True)
        subprocess.run(["obabel", "-ismi", str(lig_smi), "-opdbqt", "-O", str(lig_pdbqt), "--gen3d"], check=True)

        coords = []
        with open(pdb, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith(("ATOM", "HETATM")):
                    coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        arr = np.asarray(coords, dtype=np.float32)
        center = (arr.min(axis=0) + arr.max(axis=0)) / 2.0
        size = np.minimum(np.maximum(arr.max(axis=0) - arr.min(axis=0) + 2.0 * padding, 16.0), max_box)
        subprocess.run([
            "vina", "--receptor", str(rec_pdbqt), "--ligand", str(lig_pdbqt),
            "--center_x", f"{center[0]:.3f}", "--center_y", f"{center[1]:.3f}", "--center_z", f"{center[2]:.3f}",
            "--size_x", f"{size[0]:.3f}", "--size_y", f"{size[1]:.3f}", "--size_z", f"{size[2]:.3f}",
            "--exhaustiveness", str(exhaustiveness), "--num_modes", str(num_modes), "--out", str(docked),
        ], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build unified 5D geometry + 72D interaction chemistry pose sidecars.")
    parser.add_argument("--pose_root", required=True, help="Root directory containing docked *_out.pdbqt folders.")
    parser.add_argument("--pdb_dir", required=True, help="Directory containing receptor PDB files.")
    parser.add_argument("--splits", nargs="+", default=["train", "valid", "validation", "test"])
    parser.add_argument("--top_k_pose", type=int, default=5)
    parser.add_argument("--run_vina", action="store_true", help="Run blind Vina docking before feature extraction.")
    parser.add_argument("--example_dir", default="", help="Directory with protein.fa and smiles.txt (for --run_vina).")
    args = parser.parse_args()

    pdb_dir = Path(args.pdb_dir)
    if args.run_vina:
        run_vina_docking(Path(args.example_dir or Path(args.pose_root).parent), pdb_dir)

    ok, skip = 0, 0
    for sample_dir in _iter_sample_dirs(Path(args.pose_root), args.splits):
        sample_id = sample_dir.name
        pdb = _find_pdb(pdb_dir, sample_id)
        pdbqts = sorted(sample_dir.glob("*_out.pdbqt"))
        if pdb is None or not pdbqts:
            skip += 1
            continue
        extract_pose_and_chem(pdb, pdbqts[0], sample_dir / f"{sample_id}_posefeat.npz", top_k=args.top_k_pose)
        ok += 1
    print(f"Done: extracted={ok}, skipped={skip}", flush=True)


if __name__ == "__main__":
    main()
