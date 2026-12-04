from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple, List, Dict

import numpy as np


BACKBONE_ATOMS = {"N", "CA", "C", "O", "OXT"}
METAL_LIGANDS = {"MG", "CA", "ZN", "MN"}

INTERACTION_GEOM_V1_NAMES = np.asarray([
    "all_min_dist_min",
    "all_min_dist_mean",
    "all_min_dist_std",
    "all_contact4_freq",
    "all_contact6_freq",
    "all_contact8_freq",
    "all_lig_atom_contact4_frac_mean",
    "all_lig_atom_contact6_frac_mean",
    "side_min_dist_min",
    "side_min_dist_mean",
    "side_min_dist_std",
    "side_contact4_freq",
    "side_contact6_freq",
    "side_contact8_freq",
    "side_lig_atom_contact4_frac_mean",
    "side_lig_atom_contact6_frac_mean",
], dtype=object)

METAL_COORD_V1_NAMES = np.asarray([
    "is_MG",
    "is_CA",
    "is_ZN",
    "is_MN",
    "min_coord_atom_dist_min",
    "min_coord_atom_dist_mean",
    "min_coord_atom_dist_std",
    "min_O_dist_min",
    "min_N_dist_min",
    "min_S_dist_min",
    "coord_contact_freq_2p8",
    "coord_contact_freq_3p5",
    "O_contact_freq_2p8",
    "N_contact_freq_2p8",
    "S_contact_freq_2p8",
    "ONS_contact_freq_4p0",
    "coord_atom_count_mean_2p8",
    "coord_atom_count_max_2p8",
    "coord_atom_count_mean_3p5",
    "coord_atom_count_max_3p5",
], dtype=object)


def _build_chem_interaction_v2_names() -> np.ndarray:
    names = []
    ligand_cats = [
        "all", "O", "N", "S", "P", "halogen", "metal", "C",
        "acceptor", "donor", "hydrophobe", "aromatic",
    ]
    for cat in ligand_cats:
        names.extend([
            f"lig_{cat}_min_dist_min",
            f"lig_{cat}_min_dist_mean",
            f"lig_{cat}_contact3p5_freq",
            f"lig_{cat}_contact6p0_freq",
        ])
    pair_names = [
        "acidicO_ligMetal",
        "hisN_ligMetal",
        "cysS_ligMetal",
        "protO_ligMetal",
        "protDonor_ligAcceptor",
        "protAcceptor_ligDonor",
        "protHydrophobe_ligHydrophobe",
        "protBasicN_ligO",
    ]
    for pair in pair_names:
        names.extend([
            f"pair_{pair}_min_dist_min",
            f"pair_{pair}_min_dist_mean",
            f"pair_{pair}_contact_freq",
        ])
    return np.asarray(names, dtype=object)


CHEM_INTERACTION_V2_NAMES = _build_chem_interaction_v2_names()



def log(msg: str) -> None:
    print(msg, flush=True)


def find_pdb(pdb_dir: Optional[Path], sample_id: str) -> Optional[Path]:
    if pdb_dir is None:
        return None
    candidates = [
        pdb_dir / f"{sample_id}.pdb",
        pdb_dir / sample_id / f"{sample_id}.pdb",
    ]
    for p in candidates:
        if p.exists():
            return p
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
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            res_keys.append((chain, resseq, icode, resname))
            ca_xyz.append([x, y, z])
    ca_xyz = np.asarray(ca_xyz, dtype=np.float32)
    if ca_xyz.shape[0] == 0:
        raise RuntimeError(f"no CA atoms found in {pdb_file}")
    return np.asarray(res_keys, dtype=object), ca_xyz


def _is_hydrogen_pdb_atom(line: str, atom_name: str) -> bool:
    element = line[76:78].strip().upper() if len(line) >= 78 else ""
    if element:
        return element == "H" or element.startswith("D")
    return atom_name.upper().startswith("H")


def _guess_pdb_element(line: str, atom_name: str) -> str:
    """Best-effort element parser for PDB ATOM records.

    For protein ATOM lines, the element column is usually reliable. If absent,
    use atom-name convention. This intentionally maps alpha-carbon atom name
    CA to element C, not calcium, because it comes from protein ATOM records.
    """
    element = line[76:78].strip().upper() if len(line) >= 78 else ""
    if element:
        return element
    name = ''.join(ch for ch in atom_name.strip().upper() if ch.isalpha())
    if not name:
        return ""
    # Protein atom names such as CA/CB/CD/CE are carbons; OD/OG oxygen; ND/NE nitrogen; SG sulfur.
    return name[0]


def load_residue_heavy_atoms_from_pdb(pdb_file: Path):
    """Load residue-aligned all-heavy and side-chain-heavy atoms from a full-atom PDB."""
    residues = {}
    order = []
    with open(pdb_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            altloc = line[16].strip()
            if altloc not in ("", "A"):
                continue
            atom = line[12:16].strip()
            atom_upper = atom.upper()
            if _is_hydrogen_pdb_atom(line, atom_upper):
                continue
            chain = line[21].strip()
            resseq = int(line[22:26])
            icode = line[26].strip()
            resname = line[17:20].strip()
            key = (chain, resseq, icode)
            if key not in residues:
                residues[key] = {
                    "resname": resname,
                    "all": [],
                    "side": [],
                    "ca": None,
                }
                order.append(key)
            xyz = [
                float(line[30:38]),
                float(line[38:46]),
                float(line[46:54]),
            ]
            residues[key]["all"].append(xyz)
            if atom_upper == "CA":
                residues[key]["ca"] = xyz
            if atom_upper not in BACKBONE_ATOMS:
                residues[key]["side"].append(xyz)

    res_keys, all_atoms, side_atoms, ca_xyz = [], [], [], []
    for key in order:
        rec = residues[key]
        if rec["ca"] is None:
            continue
        ca = np.asarray(rec["ca"], dtype=np.float32).reshape(1, 3)
        all_xyz = np.asarray(rec["all"], dtype=np.float32)
        if all_xyz.size == 0:
            all_xyz = ca
        side_xyz = np.asarray(rec["side"], dtype=np.float32)
        if side_xyz.size == 0:
            side_xyz = all_xyz if all_xyz.size > 0 else ca
        res_keys.append((key[0], key[1], key[2], rec["resname"]))
        all_atoms.append(all_xyz.reshape(-1, 3))
        side_atoms.append(side_xyz.reshape(-1, 3))
        ca_xyz.append(ca.reshape(3))

    if not res_keys:
        raise RuntimeError(f"no full-atom residues with CA found in {pdb_file}")
    return (
        np.asarray(res_keys, dtype=object),
        all_atoms,
        side_atoms,
        np.asarray(ca_xyz, dtype=np.float32),
    )


def load_residue_coord_atoms_from_pdb(pdb_file: Path):
    """Load O/N/S protein atoms per residue for metal coordination features.

    O/N/S sets include backbone atoms, especially backbone carbonyl O, because
    metals may coordinate to backbone oxygen. Hydrogens are excluded.
    """
    residues: Dict[Tuple[str, int, str], dict] = {}
    order = []
    with open(pdb_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            altloc = line[16].strip()
            # LigBind also contains alternate-location labels 1/2 and B.
            if altloc not in ("", "A"):
                continue
            atom = line[12:16].strip()
            atom_upper = atom.upper()
            if _is_hydrogen_pdb_atom(line, atom_upper):
                continue
            chain = line[21].strip()
            resseq = int(line[22:26])
            icode = line[26].strip()
            resname = line[17:20].strip()
            key = (chain, resseq, icode)
            if key not in residues:
                residues[key] = {
                    "resname": resname,
                    "ca": None,
                    "coord": [],
                    "O": [],
                    "N": [],
                    "S": [],
                }
                order.append(key)
            xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            if atom_upper == "CA":
                residues[key]["ca"] = xyz
            element = _guess_pdb_element(line, atom_upper)
            if element in {"O", "N", "S"}:
                residues[key]["coord"].append(xyz)
                residues[key][element].append(xyz)

    res_keys, coord_atoms, o_atoms, n_atoms, s_atoms, ca_xyz = [], [], [], [], [], []
    empty = np.zeros((0, 3), dtype=np.float32)
    for key in order:
        rec = residues[key]
        if rec["ca"] is None:
            continue
        res_keys.append((key[0], key[1], key[2], rec["resname"]))
        coord_atoms.append(np.asarray(rec["coord"], dtype=np.float32).reshape(-1, 3) if rec["coord"] else empty)
        o_atoms.append(np.asarray(rec["O"], dtype=np.float32).reshape(-1, 3) if rec["O"] else empty)
        n_atoms.append(np.asarray(rec["N"], dtype=np.float32).reshape(-1, 3) if rec["N"] else empty)
        s_atoms.append(np.asarray(rec["S"], dtype=np.float32).reshape(-1, 3) if rec["S"] else empty)
        ca_xyz.append(np.asarray(rec["ca"], dtype=np.float32))

    if not res_keys:
        raise RuntimeError(f"no residues with CA found in {pdb_file}")
    return (
        np.asarray(res_keys, dtype=object),
        coord_atoms,
        o_atoms,
        n_atoms,
        s_atoms,
        np.asarray(ca_xyz, dtype=np.float32),
    )


def choose_ligand_pdbqt(sample_dir: Path, sample_id: str) -> Path:
    pdbqts = sorted(sample_dir.glob("*.pdbqt"))
    if not pdbqts:
        raise FileNotFoundError(f"No pdbqt found in {sample_dir}")

    out_files = [
        p for p in pdbqts
        if p.name.endswith("_out.pdbqt")
        and "receptor" not in p.name.lower()
        and "clean" not in p.name.lower()
    ]
    if out_files:
        return out_files[0]

    ligand_files = [
        p for p in pdbqts
        if "receptor" not in p.name.lower()
        and "clean" not in p.name.lower()
        and not p.name.endswith("_receptor.pdbqt")
    ]
    if ligand_files:
        return ligand_files[0]

    raise FileNotFoundError(f"No ligand pdbqt found in {sample_dir}")


def infer_ligand_code(sample_dir: Path, sample_id: str, pdbqt_path: Optional[Path] = None) -> str:
    """Infer ligand code from selected output pdbqt name first, then sdf files."""
    if pdbqt_path is not None:
        name = pdbqt_path.name
        if name.endswith("_out.pdbqt"):
            stem = name[:-len("_out.pdbqt")]
            prefix = f"{sample_id}_"
            if stem.startswith(prefix):
                return stem[len(prefix):].upper()
            parts = stem.split("_")
            if parts:
                return parts[-1].upper()
    sdfs = sorted(sample_dir.glob("*.sdf"))
    if sdfs:
        return sdfs[0].stem.upper()
    return "UNKNOWN"


def load_topk_ligand_xyz_from_pdbqt(pdbqt_file: Path, top_k: int = 5) -> List[np.ndarray]:
    poses = []
    cur = []
    in_model = False
    saw_model = False

    with open(pdbqt_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("MODEL"):
                saw_model = True
                cur = []
                in_model = True
                continue
            if line.startswith("ENDMDL"):
                if len(cur) > 0:
                    poses.append(np.asarray(cur, dtype=np.float32))
                cur = []
                in_model = False
                if len(poses) >= top_k:
                    break
                continue
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            if saw_model and not in_model:
                continue
            atom_name = line[12:16].strip().upper()
            tail = line[77:].strip().split()
            atom_type = tail[-1].upper() if tail else line[76:78].strip().upper()
            if atom_name.startswith("H") or atom_type.startswith("H"):
                continue
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            cur.append([x, y, z])

    if len(poses) == 0 and len(cur) > 0:
        poses.append(np.asarray(cur, dtype=np.float32))

    if len(poses) == 0:
        raise RuntimeError(f"No ligand atoms found in {pdbqt_file}")

    return poses[:top_k]


def make_pose5(ca_xyz: np.ndarray, poses_xyz: Sequence[np.ndarray]) -> np.ndarray:
    all_min_dist = []
    all_contact_4 = []
    all_contact_6 = []
    all_contact_8 = []

    for lig_xyz in poses_xyz:
        d = np.linalg.norm(ca_xyz[:, None, :] - lig_xyz[None, :, :], axis=-1)
        min_dist = d.min(axis=1)
        all_min_dist.append(min_dist)
        all_contact_4.append((min_dist <= 4.0).astype(np.float32))
        all_contact_6.append((min_dist <= 6.0).astype(np.float32))
        all_contact_8.append((min_dist <= 8.0).astype(np.float32))

    all_min_dist = np.stack(all_min_dist, axis=0)
    all_contact_4 = np.stack(all_contact_4, axis=0)
    all_contact_6 = np.stack(all_contact_6, axis=0)
    all_contact_8 = np.stack(all_contact_8, axis=0)

    feat = np.stack([
        all_min_dist.min(axis=0),
        all_min_dist.mean(axis=0),
        all_contact_4.max(axis=0),
        all_contact_6.max(axis=0),
        all_contact_8.max(axis=0),
    ], axis=-1).astype(np.float32)
    return feat


def _residue_pose_stats(atom_sets: Sequence[np.ndarray], lig_xyz: np.ndarray):
    n_res = len(atom_sets)
    min_dist = np.zeros(n_res, dtype=np.float32)
    contact4 = np.zeros(n_res, dtype=np.float32)
    contact6 = np.zeros(n_res, dtype=np.float32)
    contact8 = np.zeros(n_res, dtype=np.float32)
    lig_contact4_frac = np.zeros(n_res, dtype=np.float32)
    lig_contact6_frac = np.zeros(n_res, dtype=np.float32)
    denom = float(max(lig_xyz.shape[0], 1))

    for i, atoms in enumerate(atom_sets):
        atoms = np.asarray(atoms, dtype=np.float32).reshape(-1, 3)
        if atoms.shape[0] == 0 or lig_xyz.shape[0] == 0:
            min_dist[i] = 30.0
            continue
        d = np.linalg.norm(atoms[:, None, :] - lig_xyz[None, :, :], axis=-1)
        min_dist[i] = float(d.min())
        residue_to_lig = d.min(axis=1)
        lig_to_residue = d.min(axis=0)
        contact4[i] = float((residue_to_lig <= 4.0).any())
        contact6[i] = float((residue_to_lig <= 6.0).any())
        contact8[i] = float((residue_to_lig <= 8.0).any())
        lig_contact4_frac[i] = float((lig_to_residue <= 4.0).sum()) / denom
        lig_contact6_frac[i] = float((lig_to_residue <= 6.0).sum()) / denom
    return min_dist, contact4, contact6, contact8, lig_contact4_frac, lig_contact6_frac


def _aggregate_interaction_channel(atom_sets: Sequence[np.ndarray], poses_xyz: Sequence[np.ndarray]) -> np.ndarray:
    min_d, c4, c6, c8, lig_c4, lig_c6 = [], [], [], [], [], []
    for lig_xyz in poses_xyz:
        stats = _residue_pose_stats(atom_sets, lig_xyz)
        min_d.append(stats[0])
        c4.append(stats[1])
        c6.append(stats[2])
        c8.append(stats[3])
        lig_c4.append(stats[4])
        lig_c6.append(stats[5])

    min_d = np.stack(min_d, axis=0)
    c4 = np.stack(c4, axis=0)
    c6 = np.stack(c6, axis=0)
    c8 = np.stack(c8, axis=0)
    lig_c4 = np.stack(lig_c4, axis=0)
    lig_c6 = np.stack(lig_c6, axis=0)
    return np.stack([
        min_d.min(axis=0),
        min_d.mean(axis=0),
        min_d.std(axis=0),
        c4.mean(axis=0),
        c6.mean(axis=0),
        c8.mean(axis=0),
        lig_c4.mean(axis=0),
        lig_c6.mean(axis=0),
    ], axis=-1).astype(np.float32)


def make_interaction_geom_feat_v1(
    all_heavy_atoms: Sequence[np.ndarray],
    sidechain_heavy_atoms: Sequence[np.ndarray],
    poses_xyz: Sequence[np.ndarray],
) -> np.ndarray:
    all_feat = _aggregate_interaction_channel(all_heavy_atoms, poses_xyz)
    side_feat = _aggregate_interaction_channel(sidechain_heavy_atoms, poses_xyz)
    return np.concatenate([all_feat, side_feat], axis=-1).astype(np.float32)


def _min_dist_to_lig(atom_sets: Sequence[np.ndarray], lig_xyz: np.ndarray, default: float = 30.0) -> np.ndarray:
    out = np.full(len(atom_sets), float(default), dtype=np.float32)
    if lig_xyz.shape[0] == 0:
        return out
    for i, atoms in enumerate(atom_sets):
        atoms = np.asarray(atoms, dtype=np.float32).reshape(-1, 3)
        if atoms.shape[0] == 0:
            continue
        d = np.linalg.norm(atoms[:, None, :] - lig_xyz[None, :, :], axis=-1)
        out[i] = float(d.min())
    return out


def _coord_atom_count(atom_sets: Sequence[np.ndarray], lig_xyz: np.ndarray, threshold: float) -> np.ndarray:
    out = np.zeros(len(atom_sets), dtype=np.float32)
    if lig_xyz.shape[0] == 0:
        return out
    for i, atoms in enumerate(atom_sets):
        atoms = np.asarray(atoms, dtype=np.float32).reshape(-1, 3)
        if atoms.shape[0] == 0:
            continue
        d = np.linalg.norm(atoms[:, None, :] - lig_xyz[None, :, :], axis=-1)
        atom_min = d.min(axis=1)
        out[i] = float((atom_min <= threshold).sum())
    return out


def make_metal_coord_feat_v1(
    ligand_code: str,
    coord_atoms: Sequence[np.ndarray],
    o_atoms: Sequence[np.ndarray],
    n_atoms: Sequence[np.ndarray],
    s_atoms: Sequence[np.ndarray],
    poses_xyz: Sequence[np.ndarray],
) -> np.ndarray:
    """Generate [N_res, 20] metal coordination features for MG/CA/ZN/MN.

    distances are raw Angstrom values here; downstream dataset code should normalize
    distance-like columns before feeding the model.
    """
    lig = ligand_code.upper()
    if lig not in METAL_LIGANDS:
        raise ValueError(f"make_metal_coord_feat_v1 called for non-metal ligand: {ligand_code}")
    n_res = len(coord_atoms)
    type_feat = np.zeros((n_res, 4), dtype=np.float32)
    type_index = {"MG": 0, "CA": 1, "ZN": 2, "MN": 3}[lig]
    type_feat[:, type_index] = 1.0

    coord_min_list, o_min_list, n_min_list, s_min_list = [], [], [], []
    c28_list, c35_list, o28_list, n28_list, s28_list, c40_list = [], [], [], [], [], []
    count28_list, count35_list = [], []

    for lig_xyz in poses_xyz:
        coord_min = _min_dist_to_lig(coord_atoms, lig_xyz)
        o_min = _min_dist_to_lig(o_atoms, lig_xyz)
        n_min = _min_dist_to_lig(n_atoms, lig_xyz)
        s_min = _min_dist_to_lig(s_atoms, lig_xyz)
        coord_min_list.append(coord_min)
        o_min_list.append(o_min)
        n_min_list.append(n_min)
        s_min_list.append(s_min)

        c28_list.append((coord_min <= 2.8).astype(np.float32))
        c35_list.append((coord_min <= 3.5).astype(np.float32))
        o28_list.append((o_min <= 2.8).astype(np.float32))
        n28_list.append((n_min <= 2.8).astype(np.float32))
        s28_list.append((s_min <= 2.8).astype(np.float32))
        c40_list.append((coord_min <= 4.0).astype(np.float32))
        count28_list.append(_coord_atom_count(coord_atoms, lig_xyz, 2.8))
        count35_list.append(_coord_atom_count(coord_atoms, lig_xyz, 3.5))

    coord_min = np.stack(coord_min_list, axis=0)
    o_min = np.stack(o_min_list, axis=0)
    n_min = np.stack(n_min_list, axis=0)
    s_min = np.stack(s_min_list, axis=0)
    c28 = np.stack(c28_list, axis=0)
    c35 = np.stack(c35_list, axis=0)
    o28 = np.stack(o28_list, axis=0)
    n28 = np.stack(n28_list, axis=0)
    s28 = np.stack(s28_list, axis=0)
    c40 = np.stack(c40_list, axis=0)
    count28 = np.stack(count28_list, axis=0)
    count35 = np.stack(count35_list, axis=0)

    feat_rest = np.stack([
        coord_min.min(axis=0),
        coord_min.mean(axis=0),
        coord_min.std(axis=0),
        o_min.min(axis=0),
        n_min.min(axis=0),
        s_min.min(axis=0),
        c28.mean(axis=0),
        c35.mean(axis=0),
        o28.mean(axis=0),
        n28.mean(axis=0),
        s28.mean(axis=0),
        c40.mean(axis=0),
        count28.mean(axis=0),
        count28.max(axis=0),
        count35.mean(axis=0),
        count35.max(axis=0),
    ], axis=-1).astype(np.float32)
    return np.concatenate([type_feat, feat_rest], axis=-1).astype(np.float32)




def _empty_xyz() -> np.ndarray:
    return np.zeros((0, 3), dtype=np.float32)


def _append_atom(atom_sets: Dict[str, list], categories: Sequence[str], xyz: Sequence[float]) -> None:
    for cat in categories:
        atom_sets[cat].append(xyz)


def _finalize_atom_set_dict(rows: Sequence[Dict[str, list]], categories: Sequence[str]) -> Dict[str, List[np.ndarray]]:
    out: Dict[str, List[np.ndarray]] = {cat: [] for cat in categories}
    empty = _empty_xyz()
    for row in rows:
        for cat in categories:
            vals = row.get(cat, [])
            if vals:
                out[cat].append(np.asarray(vals, dtype=np.float32).reshape(-1, 3))
            else:
                out[cat].append(empty)
    return out


def load_residue_chem_atom_sets_from_pdb(pdb_file: Path):
    """Load residue-wise protein atom sets used by universal chem-interaction v2.

    The categories are chemistry-type based, not ligand-name based. They are
    intentionally approximate and deterministic so they can be computed for any
    protein PDB without labels or native ligand coordinates.
    """
    categories = [
        "all", "side", "O", "N", "S", "acidic_O", "his_N", "cys_S",
        "donor", "acceptor", "hydrophobe", "basic_N", "aromatic",
    ]
    residues: Dict[Tuple[str, int, str], dict] = {}
    order = []
    aromatic_res = {"PHE", "TYR", "TRP", "HIS", "HID", "HIE", "HIP"}
    hydrophobe_res = {"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "TYR", "PRO", "CYS"}

    with open(pdb_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            altloc = line[16].strip()
            # LigBind also contains alternate-location labels 1/2 and B.
            # Accept the common first-conformer labels so residue keys stay
            # aligned with the CA-based pose features.
            if altloc not in ("", "A", "1", "2", "B"):
                continue
            atom = line[12:16].strip()
            atom_upper = atom.upper()
            if _is_hydrogen_pdb_atom(line, atom_upper):
                continue
            chain = line[21].strip()
            resseq = int(line[22:26])
            icode = line[26].strip()
            resname = line[17:20].strip().upper()
            key = (chain, resseq, icode)
            if key not in residues:
                residues[key] = {
                    "resname": resname,
                    "ca": None,
                    "sets": {cat: [] for cat in categories},
                }
                order.append(key)

            xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            element = _guess_pdb_element(line, atom_upper)
            if atom_upper == "CA":
                residues[key]["ca"] = xyz

            cats = ["all"]
            if atom_upper not in BACKBONE_ATOMS:
                cats.append("side")
            if element in {"O", "N", "S"}:
                cats.append(element)
            # Protein donor/acceptor proxies. These are intentionally broad;
            # the model/head can learn which are useful for each ligand type.
            if element in {"N"} or (element in {"O", "S"} and resname in {"SER", "THR", "TYR", "CYS", "ASN", "GLN"}):
                cats.append("donor")
            if element in {"O", "N", "S"}:
                cats.append("acceptor")
            if resname in {"ASP", "GLU"} and atom_upper in {"OD1", "OD2", "OE1", "OE2"}:
                cats.append("acidic_O")
            if resname in {"HIS", "HID", "HIE", "HIP"} and atom_upper in {"ND1", "NE2"}:
                cats.append("his_N")
            if resname in {"CYS", "CYX", "CYM"} and atom_upper == "SG":
                cats.append("cys_S")
            if resname in {"LYS"} and atom_upper == "NZ":
                cats.append("basic_N")
            if resname in {"ARG"} and atom_upper in {"NE", "NH1", "NH2"}:
                cats.append("basic_N")
            if resname in {"HIS", "HID", "HIE", "HIP"} and atom_upper in {"ND1", "NE2"}:
                cats.append("basic_N")
            if resname in hydrophobe_res and element == "C" and atom_upper not in BACKBONE_ATOMS:
                cats.append("hydrophobe")
            if resname in aromatic_res and atom_upper not in BACKBONE_ATOMS and element in {"C", "N"}:
                cats.append("aromatic")
            _append_atom(residues[key]["sets"], cats, xyz)

    res_keys, rows, ca_xyz = [], [], []
    for key in order:
        rec = residues[key]
        if rec["ca"] is None:
            continue
        res_keys.append((key[0], key[1], key[2], rec["resname"]))
        rows.append(rec["sets"])
        ca_xyz.append(np.asarray(rec["ca"], dtype=np.float32))

    if not res_keys:
        raise RuntimeError(f"no residues with CA found in {pdb_file}")
    return (
        np.asarray(res_keys, dtype=object),
        _finalize_atom_set_dict(rows, categories),
        np.asarray(ca_xyz, dtype=np.float32),
    )


def _pdbqt_atom_element(atom_name: str, atom_type: str) -> str:
    t = (atom_type or "").strip().upper()
    name = ''.join(ch for ch in (atom_name or "").strip().upper() if ch.isalpha())
    if t in {"CL", "BR"}:
        return t
    if t in {"F", "I", "P", "S", "N", "O", "C", "A"}:
        return "C" if t == "A" else t
    # Common AutoDock atom types such as OA, NA, SA, HD, Mg, Zn.
    if len(t) >= 2 and t[:2] in {"MG", "ZN", "MN", "FE", "CU", "CO", "NI", "CA"}:
        return t[:2]
    if t.startswith("O"):
        return "O"
    if t.startswith("N"):
        return "N"
    if t.startswith("S"):
        return "S"
    if t.startswith("C"):
        return "C"
    if name[:2] in {"CL", "BR", "MG", "ZN", "MN", "FE", "CU", "CO", "NI", "CA"}:
        return name[:2]
    if name:
        return name[0]
    return ""


def _ligand_atom_categories(atom_name: str, atom_type: str) -> List[str]:
    t = (atom_type or "").strip().upper()
    element = _pdbqt_atom_element(atom_name, atom_type)
    cats = ["all"]
    metals = {"MG", "CA", "ZN", "MN", "FE", "CU", "CO", "NI", "NA", "K", "CD", "HG"}
    halogens = {"F", "CL", "BR", "I"}
    if element in {"O", "N", "S", "P", "C"}:
        cats.append(element)
    if element in halogens:
        cats.append("halogen")
    if element in metals:
        cats.append("metal")
    if element == "C" or t == "A":
        cats.extend(["hydrophobe"])
    if t == "A":
        cats.append("aromatic")
    # PDBQT acceptor atom types often use OA/NA/SA. We also mark O/S as
    # acceptor-like to support ligands where atom typing is coarse.
    if t in {"OA", "NA", "SA"} or element in {"O", "S"}:
        cats.append("acceptor")
    # Coarse donor proxy; hydrogens are skipped, so N/O/S heavy atoms are used.
    if element in {"N", "O", "S"}:
        cats.append("donor")
    # Keep unique order.
    out = []
    for c in cats:
        if c not in out:
            out.append(c)
    return out


def _finalize_lig_pose(cur: Dict[str, list], categories: Sequence[str]) -> Dict[str, np.ndarray]:
    empty = _empty_xyz()
    return {
        cat: (np.asarray(cur.get(cat, []), dtype=np.float32).reshape(-1, 3) if cur.get(cat) else empty)
        for cat in categories
    }


def load_topk_ligand_atom_sets_from_pdbqt(pdbqt_file: Path, top_k: int = 5) -> List[Dict[str, np.ndarray]]:
    categories = [
        "all", "O", "N", "S", "P", "halogen", "metal", "C",
        "acceptor", "donor", "hydrophobe", "aromatic",
    ]
    poses: List[Dict[str, np.ndarray]] = []
    cur: Dict[str, list] = {cat: [] for cat in categories}
    in_model = False
    saw_model = False

    with open(pdbqt_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("MODEL"):
                saw_model = True
                cur = {cat: [] for cat in categories}
                in_model = True
                continue
            if line.startswith("ENDMDL"):
                pose = _finalize_lig_pose(cur, categories)
                if pose["all"].shape[0] > 0:
                    poses.append(pose)
                cur = {cat: [] for cat in categories}
                in_model = False
                if len(poses) >= top_k:
                    break
                continue
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            if saw_model and not in_model:
                continue
            atom_name = line[12:16].strip().upper()
            tail = line[77:].strip().split()
            atom_type = tail[-1].upper() if tail else line[76:78].strip().upper()
            element = _pdbqt_atom_element(atom_name, atom_type)
            if atom_name.startswith("H") or atom_type.startswith("H") or element == "H":
                continue
            xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            for cat in _ligand_atom_categories(atom_name, atom_type):
                cur[cat].append(xyz)

    if len(poses) == 0 and cur.get("all"):
        poses.append(_finalize_lig_pose(cur, categories))
    if len(poses) == 0:
        raise RuntimeError(f"No ligand atoms found in {pdbqt_file}")
    return poses[:top_k]


def _min_dist_for_pair(prot_sets: Sequence[np.ndarray], lig_xyz: np.ndarray, default: float = 30.0) -> np.ndarray:
    out = np.full(len(prot_sets), float(default), dtype=np.float32)
    if lig_xyz.shape[0] == 0:
        return out
    for i, atoms in enumerate(prot_sets):
        atoms = np.asarray(atoms, dtype=np.float32).reshape(-1, 3)
        if atoms.shape[0] == 0:
            continue
        d = np.linalg.norm(atoms[:, None, :] - lig_xyz[None, :, :], axis=-1)
        out[i] = float(d.min())
    return out


def _aggregate_ligand_category_features(prot_sets: Sequence[np.ndarray], ligand_pose_sets: Sequence[Dict[str, np.ndarray]], ligand_cat: str) -> np.ndarray:
    min_list, c35_list, c60_list = [], [], []
    for pose in ligand_pose_sets:
        lig_xyz = pose.get(ligand_cat, _empty_xyz())
        min_d = _min_dist_for_pair(prot_sets, lig_xyz)
        min_list.append(min_d)
        c35_list.append((min_d <= 3.5).astype(np.float32))
        c60_list.append((min_d <= 6.0).astype(np.float32))
    min_arr = np.stack(min_list, axis=0)
    c35 = np.stack(c35_list, axis=0)
    c60 = np.stack(c60_list, axis=0)
    return np.stack([
        min_arr.min(axis=0),
        min_arr.mean(axis=0),
        c35.mean(axis=0),
        c60.mean(axis=0),
    ], axis=-1).astype(np.float32)


def _aggregate_compatible_pair_features(
    protein_atom_sets: Dict[str, List[np.ndarray]],
    ligand_pose_sets: Sequence[Dict[str, np.ndarray]],
    protein_cat: str,
    ligand_cat: str,
    threshold: float,
) -> np.ndarray:
    prot_sets = protein_atom_sets[protein_cat]
    min_list, contact_list = [], []
    for pose in ligand_pose_sets:
        lig_xyz = pose.get(ligand_cat, _empty_xyz())
        min_d = _min_dist_for_pair(prot_sets, lig_xyz)
        min_list.append(min_d)
        contact_list.append((min_d <= threshold).astype(np.float32))
    min_arr = np.stack(min_list, axis=0)
    contact = np.stack(contact_list, axis=0)
    return np.stack([
        min_arr.min(axis=0),
        min_arr.mean(axis=0),
        contact.mean(axis=0),
    ], axis=-1).astype(np.float32)


def make_interaction_chem_feat_v2(
    protein_atom_sets: Dict[str, List[np.ndarray]],
    ligand_pose_sets: Sequence[Dict[str, np.ndarray]],
) -> np.ndarray:
    """Universal residue-ligand chemistry interaction features [N_res, 72].

    This feature is ligand-name agnostic. It uses protein atom categories and
    ligand atom categories / coarse interaction compatibility, all computed from
    the predicted docked poses.
    """
    ligand_cats = [
        "all", "O", "N", "S", "P", "halogen", "metal", "C",
        "acceptor", "donor", "hydrophobe", "aromatic",
    ]
    feats = []
    for cat in ligand_cats:
        feats.append(_aggregate_ligand_category_features(protein_atom_sets["all"], ligand_pose_sets, cat))

    pair_specs = [
        ("acidic_O", "metal", 3.5),
        ("his_N", "metal", 3.5),
        ("cys_S", "metal", 3.5),
        ("O", "metal", 3.5),
        ("donor", "acceptor", 3.5),
        ("acceptor", "donor", 3.5),
        ("hydrophobe", "hydrophobe", 4.5),
        ("basic_N", "O", 4.5),
    ]
    for pcat, lcat, thr in pair_specs:
        feats.append(_aggregate_compatible_pair_features(protein_atom_sets, ligand_pose_sets, pcat, lcat, thr))

    return np.concatenate(feats, axis=-1).astype(np.float32)

def _as_res_key_rows(res_keys) -> np.ndarray:
    arr = np.asarray(res_keys, dtype=object)
    if arr.size == 0:
        return np.asarray([], dtype=object)
    if arr.ndim == 2:
        return arr
    rows = []
    for row in arr.reshape(-1):
        if isinstance(row, np.ndarray):
            rows.append(row.tolist())
        elif isinstance(row, (list, tuple)):
            rows.append(list(row))
        else:
            raise ValueError(f"Bad residue key row: {row!r}")
    return np.asarray(rows, dtype=object)


def _clean_key_value(value):
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="ignore")
    if isinstance(value, np.generic):
        value = value.item()
    return str(value).strip()


def _canonical_res_key(row) -> Tuple[str, int, str]:
    vals = row.tolist() if isinstance(row, np.ndarray) else list(row)
    if len(vals) < 3:
        raise ValueError(f"Residue key must have at least chain, resseq, icode: {row!r}")
    chain = _clean_key_value(vals[0])
    resseq_raw = _clean_key_value(vals[1])
    icode = _clean_key_value(vals[2])
    try:
        resseq = int(resseq_raw)
    except ValueError:
        resseq = int(float(resseq_raw))
    return chain, resseq, icode


def _canonical_res_keys(res_keys, label: str):
    rows = _as_res_key_rows(res_keys)
    if rows.size == 0:
        raise ValueError(f"{label} is empty")
    keys = [_canonical_res_key(row) for row in rows]
    seen = set()
    dup = []
    for key in keys:
        if key in seen:
            dup.append(key)
        seen.add(key)
    if dup:
        raise ValueError(f"{label} has duplicate residue keys; first duplicates={dup[:5]}")
    return keys, rows


def align_interaction_to_target_res_keys(
    interaction_feat: np.ndarray,
    atom_res_keys,
    target_res_keys,
    sample_id: str,
):
    atom_keys, atom_rows = _canonical_res_keys(atom_res_keys, "atom_res_keys")
    target_keys, target_rows = _canonical_res_keys(target_res_keys, "target_res_keys")

    if interaction_feat.shape[0] != len(atom_keys):
        raise ValueError(
            f"{sample_id}: interaction feature/res_key length mismatch: "
            f"feat={interaction_feat.shape[0]} atom_keys={len(atom_keys)}"
        )

    if atom_keys == target_keys:
        return interaction_feat.astype(np.float32), target_rows, "exact"

    atom_set = set(atom_keys)
    target_set = set(target_keys)
    missing = [key for key in target_keys if key not in atom_set]
    extra = [key for key in atom_keys if key not in target_set]
    if missing or extra:
        raise ValueError(
            f"{sample_id}: residue keys are not one-to-one; "
            f"missing_in_pdb={missing[:5]} extra_in_pdb={extra[:5]} "
            f"n_missing={len(missing)} n_extra={len(extra)}"
        )

    index = {key: i for i, key in enumerate(atom_keys)}
    reorder_idx = np.asarray([index[key] for key in target_keys], dtype=np.int64)
    return interaction_feat[reorder_idx].astype(np.float32), target_rows, "reordered"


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
    # Prefer the preserved original 5D feature.
    for k in ["residue_geom_feat_old", "pose_geom_feat_old", "pose_feat", "feat", "x"]:
        if k in existing:
            arr = np.asarray(existing[k], dtype=np.float32)
            if arr.ndim == 2 and arr.shape[-1] == 5:
                return arr
    # If current normal keys are already 5D, keep them.
    for k in ["pose_geom_feat", "residue_geom_feat"]:
        if k in existing:
            arr = np.asarray(existing[k], dtype=np.float32)
            if arr.ndim == 2 and arr.shape[-1] == 5:
                return arr
    return None


def _target_rows_from_existing_or_atoms(existing: dict, atom_res_keys, pose5: Optional[np.ndarray], sample_id: str):
    if "res_keys" in existing and np.asarray(existing["res_keys"], dtype=object).size > 0:
        return existing["res_keys"]
    if atom_res_keys is not None and np.asarray(atom_res_keys, dtype=object).size > 0:
        return atom_res_keys
    if pose5 is not None:
        raise ValueError(f"{sample_id}: no res_keys available for safe alignment; pose5 shape={pose5.shape}")
    raise ValueError(f"{sample_id}: no target residue keys available")


def update_one(
    sample_dir: Path,
    sample_id: str,
    pdb_dir: Optional[Path],
    top_k_pose: int,
    force: bool,
    backup: bool,
    dry_run: bool,
    remove_20d_keys: bool,
    write_interaction_v1: bool,
    write_metal_coord_v1: bool,
    write_chem_interaction_v2: bool,
    interaction_only: bool,
) -> str:
    posefeat_path = sample_dir / f"{sample_id}_posefeat.npz"
    if not posefeat_path.exists():
        return "skip_missing_posefeat"

    existing = load_npz(posefeat_path)
    has_pose5 = False
    if "pose_geom_feat" in existing:
        cur = np.asarray(existing["pose_geom_feat"])
        has_pose5 = cur.ndim == 2 and cur.shape[-1] == 5
    has_interaction_v1 = (
        "interaction_geom_feat_v1" in existing
        and "interaction_geom_feat_v1_res_keys" in existing
    )
    has_metal_coord_v1 = (
        "metal_coord_feat_v1" in existing
        and "metal_coord_feat_v1_res_keys" in existing
        and "metal_coord_available" in existing
    )
    has_chem_interaction_v2 = (
        "interaction_chem_feat_v2" in existing
        and "interaction_chem_feat_v2_res_keys" in existing
        and "interaction_chem_available" in existing
    )

    need_pose5 = (not interaction_only) and (force or not has_pose5)
    need_interaction_v1 = write_interaction_v1 and (force or not has_interaction_v1)
    need_metal_coord_v1 = write_metal_coord_v1 and (force or not has_metal_coord_v1)
    need_chem_interaction_v2 = write_chem_interaction_v2 and (force or not has_chem_interaction_v2)
    if not need_pose5 and not need_interaction_v1 and not need_metal_coord_v1 and not need_chem_interaction_v2:
        return "skip_already_pose5_interaction_v1_metal_coord_v1_chem_v2"

    pose5 = get_existing_pose5(existing)
    source = "old5"

    if pose5 is None or force:
        res_keys, ca_xyz = extract_ca(existing, pdb_dir, sample_id)
        pdbqt_path = choose_ligand_pdbqt(sample_dir, sample_id)
        poses = load_topk_ligand_xyz_from_pdbqt(pdbqt_path, top_k=top_k_pose)
        pose5 = make_pose5(ca_xyz, poses)
        source = f"recomputed:{pdbqt_path.name}"
    else:
        if "ca_xyz" in existing:
            ca_xyz = np.asarray(existing["ca_xyz"], dtype=np.float32)
            res_keys = existing.get("res_keys", np.asarray([], dtype=object))
        else:
            res_keys, ca_xyz = extract_ca(existing, pdb_dir, sample_id)

    interaction_v1 = None
    interaction_source = None
    interaction_res_keys = None
    interaction_align_status = None
    if need_interaction_v1:
        pdb_path = find_pdb(pdb_dir, sample_id)
        if pdb_path is None:
            raise FileNotFoundError(f"PDB not found for {sample_id}; pass --pdb_dir to write interaction v1")
        res_keys_atoms, all_atoms, side_atoms, ca_xyz_atoms = load_residue_heavy_atoms_from_pdb(pdb_path)
        pdbqt_path = choose_ligand_pdbqt(sample_dir, sample_id)
        poses = load_topk_ligand_xyz_from_pdbqt(pdbqt_path, top_k=top_k_pose)
        interaction_raw = make_interaction_geom_feat_v1(all_atoms, side_atoms, poses)

        target_res_keys = _target_rows_from_existing_or_atoms(existing, res_keys_atoms, pose5, sample_id)
        interaction_v1, interaction_res_keys, interaction_align_status = align_interaction_to_target_res_keys(
            interaction_raw,
            res_keys_atoms,
            target_res_keys,
            sample_id,
        )
        if pose5 is not None and interaction_v1.shape[0] != pose5.shape[0]:
            raise ValueError(
                f"{sample_id}: aligned interaction length does not match pose5 length: "
                f"interaction={interaction_v1.shape[0]} pose5={pose5.shape[0]}"
            )
        interaction_source = (
            f"full_atom_pdb:{pdb_path.name};poses:{pdbqt_path.name};"
            f"top_k:{len(poses)};align:{interaction_align_status}"
        )

    metal_coord_v1 = None
    metal_coord_source = None
    metal_coord_res_keys = None
    metal_coord_align_status = None
    metal_coord_available = False
    metal_ligand_code = None
    if need_metal_coord_v1:
        pdbqt_path = None
        try:
            pdbqt_path = choose_ligand_pdbqt(sample_dir, sample_id)
            metal_ligand_code = infer_ligand_code(sample_dir, sample_id, pdbqt_path)
        except FileNotFoundError:
            metal_ligand_code = infer_ligand_code(sample_dir, sample_id, None)

        target_res_keys = existing["res_keys"] if "res_keys" in existing and np.asarray(existing["res_keys"], dtype=object).size > 0 else None
        if target_res_keys is None:
            # Need PDB residue keys even for writing zero features safely.
            pdb_path_tmp = find_pdb(pdb_dir, sample_id)
            if pdb_path_tmp is None:
                raise FileNotFoundError(f"PDB not found for {sample_id}; pass --pdb_dir to write metal features")
            target_res_keys, _ = load_residue_ca_from_pdb(pdb_path_tmp)

        target_keys, target_rows = _canonical_res_keys(target_res_keys, "target_res_keys")
        n_target = len(target_keys)

        if metal_ligand_code in METAL_LIGANDS and pdbqt_path is not None and pdbqt_path.name.endswith("_out.pdbqt"):
            pdb_path = find_pdb(pdb_dir, sample_id)
            if pdb_path is None:
                raise FileNotFoundError(f"PDB not found for {sample_id}; pass --pdb_dir to write metal coord v1")
            res_keys_coord, coord_atoms, o_atoms, n_atoms, s_atoms, ca_xyz_coord = load_residue_coord_atoms_from_pdb(pdb_path)
            poses = load_topk_ligand_xyz_from_pdbqt(pdbqt_path, top_k=top_k_pose)
            metal_raw = make_metal_coord_feat_v1(
                metal_ligand_code,
                coord_atoms,
                o_atoms,
                n_atoms,
                s_atoms,
                poses,
            )
            metal_coord_v1, metal_coord_res_keys, metal_coord_align_status = align_interaction_to_target_res_keys(
                metal_raw,
                res_keys_coord,
                target_rows,
                sample_id,
            )
            metal_coord_available = True
            metal_coord_source = (
                f"ligand:{metal_ligand_code};full_atom_pdb:{pdb_path.name};poses:{pdbqt_path.name};"
                f"top_k:{len(poses)};align:{metal_coord_align_status}"
            )
        else:
            metal_coord_v1 = np.zeros((n_target, len(METAL_COORD_V1_NAMES)), dtype=np.float32)
            metal_coord_res_keys = target_rows
            metal_coord_align_status = "zero_nonmetal_or_no_docked_pose"
            metal_coord_available = False
            metal_coord_source = f"ligand:{metal_ligand_code};zero_nonmetal_or_no_docked_pose"

        if pose5 is not None and metal_coord_v1.shape[0] != pose5.shape[0]:
            raise ValueError(
                f"{sample_id}: metal coord length does not match pose5 length: "
                f"metal={metal_coord_v1.shape[0]} pose5={pose5.shape[0]}"
            )



    chem_interaction_v2 = None
    chem_interaction_source = None
    chem_interaction_res_keys = None
    chem_interaction_align_status = None
    chem_interaction_available = False
    chem_ligand_code = None
    if need_chem_interaction_v2:
        pdbqt_path = None
        try:
            pdbqt_path = choose_ligand_pdbqt(sample_dir, sample_id)
            chem_ligand_code = infer_ligand_code(sample_dir, sample_id, pdbqt_path)
        except FileNotFoundError:
            chem_ligand_code = infer_ligand_code(sample_dir, sample_id, None)

        target_res_keys = existing["res_keys"] if "res_keys" in existing and np.asarray(existing["res_keys"], dtype=object).size > 0 else None
        if target_res_keys is None:
            pdb_path_tmp = find_pdb(pdb_dir, sample_id)
            if pdb_path_tmp is None:
                raise FileNotFoundError(f"PDB not found for {sample_id}; pass --pdb_dir to write chem interaction v2")
            target_res_keys, _ = load_residue_ca_from_pdb(pdb_path_tmp)
        target_keys, target_rows = _canonical_res_keys(target_res_keys, "target_res_keys")
        n_target = len(target_keys)

        if pdbqt_path is not None and pdbqt_path.name.endswith("_out.pdbqt"):
            pdb_path = find_pdb(pdb_dir, sample_id)
            if pdb_path is None:
                raise FileNotFoundError(f"PDB not found for {sample_id}; pass --pdb_dir to write chem interaction v2")
            res_keys_chem, protein_atom_sets, ca_xyz_chem = load_residue_chem_atom_sets_from_pdb(pdb_path)
            ligand_pose_sets = load_topk_ligand_atom_sets_from_pdbqt(pdbqt_path, top_k=top_k_pose)
            chem_raw = make_interaction_chem_feat_v2(protein_atom_sets, ligand_pose_sets)
            chem_interaction_v2, chem_interaction_res_keys, chem_interaction_align_status = align_interaction_to_target_res_keys(
                chem_raw,
                res_keys_chem,
                target_rows,
                sample_id,
            )
            chem_interaction_available = True
            chem_interaction_source = (
                f"ligand:{chem_ligand_code};full_atom_pdb:{pdb_path.name};poses:{pdbqt_path.name};"
                f"top_k:{len(ligand_pose_sets)};align:{chem_interaction_align_status}"
            )
        else:
            chem_interaction_v2 = np.zeros((n_target, len(CHEM_INTERACTION_V2_NAMES)), dtype=np.float32)
            chem_interaction_res_keys = target_rows
            chem_interaction_align_status = "zero_no_docked_pose"
            chem_interaction_available = False
            chem_interaction_source = f"ligand:{chem_ligand_code};zero_no_docked_pose"

        if pose5 is not None and chem_interaction_v2.shape[0] != pose5.shape[0]:
            raise ValueError(
                f"{sample_id}: chem interaction length does not match pose5 length: "
                f"chem={chem_interaction_v2.shape[0]} pose5={pose5.shape[0]}"
            )

    if dry_run:
        parts = [f"dry_run_ok source={source} shape={pose5.shape}"]
        if interaction_v1 is not None:
            parts.append(f"interaction_v1_shape={interaction_v1.shape}")
            parts.append(f"interaction_align={interaction_align_status}")
        if metal_coord_v1 is not None:
            parts.append(f"metal_coord_shape={metal_coord_v1.shape}")
            parts.append(f"metal_available={metal_coord_available}")
            parts.append(f"metal_ligand={metal_ligand_code}")
            parts.append(f"metal_align={metal_coord_align_status}")
        if chem_interaction_v2 is not None:
            parts.append(f"chem_v2_shape={chem_interaction_v2.shape}")
            parts.append(f"chem_available={chem_interaction_available}")
            parts.append(f"chem_ligand={chem_ligand_code}")
            parts.append(f"chem_align={chem_interaction_align_status}")
        return " ".join(parts)

    if backup:
        bak = posefeat_path.with_suffix(".npz.pose20.bak")
        if not bak.exists():
            shutil.copy2(posefeat_path, bak)

    save_dict = dict(existing)

    if not interaction_only:
        # Normal model-facing fields become 5D again.
        save_dict["pose_geom_feat"] = pose5.astype(np.float32)
        save_dict["residue_geom_feat"] = pose5.astype(np.float32)
        save_dict["pose_geom_dim"] = np.asarray([5], dtype=np.int64)
        save_dict["pose5_source"] = np.asarray([source], dtype=object)

    if interaction_v1 is not None:
        save_dict["interaction_geom_feat_v1"] = interaction_v1.astype(np.float32)
        save_dict["interaction_geom_feat_v1_dim"] = np.asarray([interaction_v1.shape[-1]], dtype=np.int64)
        save_dict["interaction_geom_feat_v1_names"] = INTERACTION_GEOM_V1_NAMES
        save_dict["interaction_geom_feat_v1_source"] = np.asarray([interaction_source], dtype=object)
        save_dict["interaction_geom_feat_v1_res_keys"] = np.asarray(interaction_res_keys, dtype=object)

    if metal_coord_v1 is not None:
        save_dict["metal_coord_feat_v1"] = metal_coord_v1.astype(np.float32)
        save_dict["metal_coord_feat_v1_dim"] = np.asarray([metal_coord_v1.shape[-1]], dtype=np.int64)
        save_dict["metal_coord_feat_v1_names"] = METAL_COORD_V1_NAMES
        save_dict["metal_coord_feat_v1_source"] = np.asarray([metal_coord_source], dtype=object)
        save_dict["metal_coord_feat_v1_res_keys"] = np.asarray(metal_coord_res_keys, dtype=object)
        save_dict["metal_coord_available"] = np.asarray(bool(metal_coord_available), dtype=np.bool_)

    if chem_interaction_v2 is not None:
        save_dict["interaction_chem_feat_v2"] = chem_interaction_v2.astype(np.float32)
        save_dict["interaction_chem_feat_v2_dim"] = np.asarray([chem_interaction_v2.shape[-1]], dtype=np.int64)
        # Store metadata as Unicode rather than object arrays so sidecars stay
        # readable in the standard PLB-SiteFusion NumPy environment.
        save_dict["interaction_chem_feat_v2_names"] = np.asarray(CHEM_INTERACTION_V2_NAMES, dtype=str)
        save_dict["interaction_chem_feat_v2_source"] = np.asarray([chem_interaction_source], dtype=str)
        save_dict["interaction_chem_feat_v2_res_keys"] = np.asarray(chem_interaction_res_keys, dtype=str)
        save_dict["interaction_chem_available"] = np.asarray(bool(chem_interaction_available), dtype=np.bool_)

    if "ca_xyz" not in save_dict:
        save_dict["ca_xyz"] = ca_xyz.astype(np.float32)
    if "res_keys" not in save_dict:
        save_dict["res_keys"] = np.asarray(res_keys, dtype=object)

    if remove_20d_keys:
        for k in ["pose_geom_feat_raw20", "enhanced_pose_dim", "enhanced_pose_source_pdbqt"]:
            save_dict.pop(k, None)

    np.savez_compressed(posefeat_path, **save_dict)
    msg = f"ok source={source} shape={pose5.shape}"
    if interaction_v1 is not None:
        msg += f" interaction_v1_shape={interaction_v1.shape} interaction_align={interaction_align_status}"
    if metal_coord_v1 is not None:
        msg += (
            f" metal_coord_shape={metal_coord_v1.shape}"
            f" metal_available={metal_coord_available}"
            f" metal_ligand={metal_ligand_code}"
            f" metal_align={metal_coord_align_status}"
        )
    if chem_interaction_v2 is not None:
        msg += (
            f" chem_v2_shape={chem_interaction_v2.shape}"
            f" chem_available={chem_interaction_available}"
            f" chem_ligand={chem_ligand_code}"
            f" chem_align={chem_interaction_align_status}"
        )
    return msg


def iter_sample_dirs(pose_root: Path, splits: Sequence[str]) -> Iterable[Tuple[str, Path]]:
    direct = [p for p in pose_root.iterdir() if p.is_dir()] if pose_root.exists() else []
    if direct and any(
        (p / f"{p.name}_out.pdbqt").exists()
        or (p / f"{p.name}_posefeat.npz").exists()
        or any(p.glob("*.pdbqt"))
        for p in direct
    ):
        for sample_dir in sorted(direct):
            yield ".", sample_dir
        return

    for split in splits:
        split_dir = pose_root / split
        if not split_dir.exists():
            log(f"[SKIP_SPLIT] {split} not found: {split_dir}")
            continue
        for sample_dir in sorted(split_dir.iterdir()):
            if sample_dir.is_dir():
                yield split, sample_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Restore Pose-5 fields and optionally add interaction / metal coordination features.")
    ap.add_argument("--pose_root", required=True)
    ap.add_argument("--pdb_dir", default=None)
    ap.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    ap.add_argument("--top_k_pose", type=int, default=5)
    ap.add_argument("--max_samples", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="Recompute requested fields even if they already exist.")
    ap.add_argument("--no_backup", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--keep_20d_keys", action="store_true", help="Do not delete raw20/enhanced metadata keys.")
    ap.add_argument(
        "--write_interaction_v1",
        action="store_true",
        help="Write interaction_geom_feat_v1 [N, 16] from full-atom PDB and top-k ligand poses.",
    )
    ap.add_argument(
        "--write_metal_coord_v1",
        action="store_true",
        help="Write metal_coord_feat_v1 [N, 20] for MG/CA/ZN/MN from full-atom PDB and top-k docked metal poses.",
    )
    ap.add_argument(
        "--write_interaction_chem_v2",
        action="store_true",
        help="Write interaction_chem_feat_v2 [N, 72] universal chemistry-type interaction features from full-atom PDB and top-k docked ligand poses.",
    )
    ap.add_argument(
        "--interaction_only",
        action="store_true",
        help="Only add sidecar features; do not overwrite pose_geom_feat/residue_geom_feat.",
    )
    args = ap.parse_args()

    pose_root = Path(args.pose_root)
    pdb_dir = Path(args.pdb_dir) if args.pdb_dir else None

    log("=" * 80)
    log("restore Pose-5 fields / add interaction or metal features in existing posefeat.npz; no docking")
    log(f"pose_root={pose_root}")
    log(f"pdb_dir={pdb_dir}")
    log(f"splits={args.splits}")
    log(f"top_k_pose={args.top_k_pose} force={args.force} dry_run={args.dry_run}")
    log(f"write_interaction_v1={args.write_interaction_v1} write_metal_coord_v1={args.write_metal_coord_v1} write_interaction_chem_v2={args.write_interaction_chem_v2} interaction_only={args.interaction_only}")
    log("=" * 80)

    stats = {}
    n_seen = 0
    for split, sample_dir in iter_sample_dirs(pose_root, args.splits):
        if args.max_samples > 0 and n_seen >= args.max_samples:
            break
        n_seen += 1
        sample_id = sample_dir.name
        try:
            status = update_one(
                sample_dir=sample_dir,
                sample_id=sample_id,
                pdb_dir=pdb_dir,
                top_k_pose=args.top_k_pose,
                force=args.force,
                backup=not args.no_backup,
                dry_run=args.dry_run,
                remove_20d_keys=not args.keep_20d_keys,
                write_interaction_v1=args.write_interaction_v1,
                write_metal_coord_v1=args.write_metal_coord_v1,
                write_chem_interaction_v2=args.write_interaction_chem_v2,
                interaction_only=args.interaction_only,
            )
            key = status.split()[0]
            stats[key] = stats.get(key, 0) + 1
            log(f"[{key.upper()}] split={split} sample={sample_id} {status}")
        except Exception as e:
            stats["fail"] = stats.get("fail", 0) + 1
            log(f"[FAIL] split={split} sample={sample_id} reason={repr(e)}")

    log("=" * 80)
    log(f"seen={n_seen}")
    log(f"stats={stats}")
    log("=" * 80)


if __name__ == "__main__":
    main()
