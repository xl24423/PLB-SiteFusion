"""Four-variant PLB-SiteFusion inference on new protein--ligand inputs."""

from __future__ import annotations

import argparse
import gc
import os
import pickle as pkl
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import periodictable
import torch
from Bio import SeqIO
from Bio.PDB import PDBParser
from Bio.PDB.DSSP import DSSP
from Bio.PDB.ResidueDepth import get_surface
from scipy.spatial import cKDTree
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import VARIANT_PRESETS, nn_config, pretrain_path, tool_dir
from .dataset import InferenceDataset, read_data_list

VARIANT_NAMES = ["fullpose", "fullpose_iondrop010", "posechem", "posechem_iondrop010"]


def _cal_mass(atom, weighted: bool = True):
    elem = atom.element
    sym = elem if len(elem) == 1 else elem[0] + elem[1].lower()
    mass = periodictable.elements.symbol(sym).mass
    return mass * np.array(atom.get_coord()) if weighted else mass


def extract_dssp(pdb_dir: Path, dssp_dir: Path, mkdssp_bin: Path) -> None:
    dssp_dir.mkdir(parents=True, exist_ok=True)
    if mkdssp_bin.exists():
        try:
            mkdssp_bin.chmod(mkdssp_bin.stat().st_mode | 0o111)
        except OSError:
            pass
    map_ss = {
        " ": [0, 0, 0, 0, 0, 0, 0, 0, 0], "-": [1, 0, 0, 0, 0, 0, 0, 0, 0],
        "H": [0, 1, 0, 0, 0, 0, 0, 0, 0], "B": [0, 0, 1, 0, 0, 0, 0, 0, 0],
        "E": [0, 0, 0, 1, 0, 0, 0, 0, 0], "G": [0, 0, 0, 0, 1, 0, 0, 0, 0],
        "I": [0, 0, 0, 0, 0, 1, 0, 0, 0], "P": [0, 0, 0, 0, 0, 0, 1, 0, 0],
        "T": [0, 0, 0, 0, 0, 0, 0, 1, 0], "S": [0, 0, 0, 0, 0, 0, 0, 0, 1],
    }
    parser = PDBParser(QUIET=True)
    for pdb_file in tqdm(sorted(pdb_dir.glob("*.pdb")), desc="DSSP"):
        out_npy = dssp_dir / f"{pdb_file.stem}.npy"
        if out_npy.exists():
            continue
        model = parser.get_structure("tmp", str(pdb_file))[0]
        try:
            dssp = DSSP(model, str(pdb_file), dssp=str(mkdssp_bin))
            keys = set(dssp.keys())
        except Exception:
            dssp, keys = {}, set()
        rows = []
        for chain in model:
            for res in chain:
                k = (chain.id, (" ", res.id[1], res.id[2]))
                rows.append(map_ss[dssp[k][2]] + list(dssp[k][3:]) if k in keys else np.zeros(20))
        arr = np.array(rows)
        if arr.dtype.kind in {"U", "S", "O"}:
            arr = np.where(arr == "NA", 0, arr).astype(np.float32)
        np.save(out_npy, arr.astype(np.float32))


def extract_pos(pdb_dir: Path, pos_dir: Path, msms_bin: Path) -> None:
    pos_dir.mkdir(parents=True, exist_ok=True)
    if msms_bin.exists():
        try:
            msms_bin.chmod(msms_bin.stat().st_mode | 0o111)
        except OSError:
            pass
    parser = PDBParser(QUIET=True)
    for pdb_file in tqdm(sorted(pdb_dir.glob("*.pdb")), desc="MSMS"):
        out_npy = pos_dir / f"{pdb_file.stem}.npy"
        if out_npy.exists():
            continue
        chain = next(parser.get_structure("model", str(pdb_file))[0].get_chains())
        try:
            surf_tree = cKDTree(get_surface(chain, MSMS=str(msms_bin)))
        except Exception:
            surf_tree = None
        coords = []
        for res in chain:
            atoms_xyz = np.array([a.get_coord() for a in res])
            closest = atoms_xyz[int(np.argmin(surf_tree.query(atoms_xyz)[0]))] if surf_tree is not None else atoms_xyz[-1]
            ca_pos = res["CA"].get_coord() if "CA" in res else res.child_list[0].get_coord()
            line, pos_s, mass_s = [], 0, 0
            for atom in res.get_atoms():
                if atom.name in {"N", "CA", "C", "O"}:
                    line.append(atom.get_coord())
                else:
                    pos_s += _cal_mass(atom, True)
                    mass_s += _cal_mass(atom, False)
            while len(line) < 4:
                line.append(list(ca_pos))
            line.extend([ca_pos if mass_s == 0 else pos_s / mass_s, closest])
            coords.append(line)
        np.save(out_npy, np.asarray(coords, dtype=np.float32))


def ensure_ankh_embeddings(fasta_path: Path, source_dir: Path, out_dir: Path, model_dir: Path, device: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    records = list(SeqIO.parse(str(fasta_path), "fasta"))
    missing = []
    for r in records:
        dst = out_dir / f"{r.id}.npy"
        if dst.exists():
            continue
        src = source_dir / f"{r.id}.npy"
        if src.exists():
            shutil.copy2(src, dst)
        else:
            missing.append(r)
    if not missing:
        return
    if not model_dir.exists():
        raise FileNotFoundError(f"Missing Ankh weights at {model_dir}; run python -m plb_sitefusion.download_weights")
    from transformers import AutoTokenizer, T5EncoderModel

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    enc = T5EncoderModel.from_pretrained(str(model_dir)).to(device).eval()
    for r in tqdm(missing, desc="Ankh"):
        seq = str(r.seq)
        ids = {k: v.to(device) for k, v in tok.batch_encode_plus([list(seq)], add_special_tokens=True, padding=True, is_split_into_words=True, return_tensors="pt").items()}
        with torch.no_grad():
            emb = enc(**ids).last_hidden_state[0, : len(seq)].cpu().numpy().astype(np.float32)
        np.save(out_dir / f"{r.id}.npy", emb)
    del enc
    gc.collect()


def ensure_molformer_embeddings(smiles_file: Path, out_pkl: Path, model_dir: Path, device: str) -> None:
    if out_pkl.exists():
        return
    if not model_dir.exists():
        raise FileNotFoundError(f"Missing MolFormer weights at {model_dir}; run python -m plb_sitefusion.download_weights")
    from transformers import AutoModel, AutoTokenizer

    smiles_map = {}
    with open(smiles_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            if len(parts) == 2:
                smiles_map[parts[0]] = parts[1]
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    enc = AutoModel.from_pretrained(str(model_dir), deterministic_eval=True, trust_remote_code=True).to(device).eval()
    out = {}
    for lig, smi in tqdm(smiles_map.items(), desc="MolFormer"):
        inp = {k: v.to(device) for k, v in tok(smi, padding=True, return_tensors="pt").items()}
        with torch.no_grad():
            out[lig] = enc(**inp).pooler_output.cpu().numpy()
    with open(out_pkl, "wb") as f:
        pkl.dump(out, f)
    del enc
    gc.collect()


def load_fusion_weights(weight_csv: str) -> dict[str, float]:
    df = pd.read_csv(weight_csv)
    row = df.sort_values("aupr", ascending=False).iloc[0] if ("aupr" in df.columns and len(df) > 1) else df.iloc[0]
    weights = {n: float(row[f"w_{n}"]) for n in VARIANT_NAMES}
    total = sum(weights.values())
    if total <= 0:
        raise ValueError(f"Fusion weights in {weight_csv} sum to {total}")
    return {k: v / total for k, v in weights.items()}


def _predict_variant(raw_dir: Path, model_dir: Path, experiment: str, batch_size: int, device: torch.device) -> pd.DataFrame:
    os.environ["PLB_SITEFUSION_EXPERIMENT"] = experiment
    for mod in list(sys.modules):
        if mod.startswith("plb_sitefusion.") and mod not in {"plb_sitefusion.predict"}:
            del sys.modules[mod]
    from .train import build_model

    ckpts = sorted(model_dir.glob("fold*.ckpt"))
    if not ckpts:
        raise FileNotFoundError(f"No fold*.ckpt in {model_dir}")
    models = []
    for ckpt in ckpts:
        m = build_model(device)
        state = torch.load(ckpt, map_location=device)
        if any(k.startswith("module.") for k in state):
            state = {k.replace("module.", "", 1): v for k, v in state.items()}
        m.load_state_dict(state, strict=False)
        m.eval()
        models.append(m)

    with open(raw_dir / "ligand.pkl", "rb") as f:
        lig_dict = pkl.load(f)
    with open(tool_dir / "repr.pkl", "rb") as f:
        repr_dict = pkl.load(f)
    repr_dict["protein_lm_max_repr"] = nn_config["protein_lm_max_repr"]
    repr_dict["protein_lm_min_repr"] = nn_config["protein_lm_min_repr"]

    fasta = raw_dir / "protein.fa"
    seq_dict = {r.id: str(r.seq) for r in SeqIO.parse(str(fasta), "fasta")}
    ds = InferenceDataset(read_data_list(str(fasta)), str(raw_dir), lig_dict, repr_dict, seq_dict=seq_dict)
    loader = DataLoader(ds, batch_size=batch_size, collate_fn=ds.collate_fn, shuffle=False)

    rows = []
    with torch.no_grad():
        for names, ligs, rfeat, ligand, xyz, pose_feat, cons_feat, mask in loader:
            rfeat, ligand, xyz = rfeat.to(device), ligand.to(device), xyz.to(device)
            pose_feat, cons_feat, mask = pose_feat.to(device), cons_feat.to(device), mask.to(device)
            probs = torch.stack([
                m(rfeat, ligand, xyz, mask, pose_geom_feat=pose_feat, conservation_feat=cons_feat).sigmoid()
                for m in models
            ], dim=0).mean(dim=0).cpu().numpy()
            mask_np = mask.cpu().numpy()
            for i, name in enumerate(names):
                n = int(mask_np[i].sum())
                rows.append({"Protein Name": name, "Ligand Name": ligs[i], f"score_{experiment}": probs[i, :n].astype(float).tolist()})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Four-variant PLB-SiteFusion inference on new inputs.")
    parser.add_argument("-if", "--input_fasta", required=True)
    parser.add_argument("-ip", "--input_pdbpath", required=True)
    parser.add_argument("-il", "--input_ligand", required=True, help="SMILES table (ligand_id SMILES per line).")
    parser.add_argument("-op", "--outpath", default="./prediction_output")
    parser.add_argument("--root", default=os.environ.get("PLB_SITEFUSION_ROOT", "data"))
    parser.add_argument("--dataset", default=os.environ.get("PLB_SITEFUSION_DATASET", "Unseen"))
    parser.add_argument("--pose_root", default="")
    parser.add_argument("--conservation_dir", default="")
    parser.add_argument("--fusion_weight_csv", required=True)
    parser.add_argument("-b", "--batch", type=int, default=1)
    args = parser.parse_args()

    device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    out_dir = Path(args.outpath).resolve()
    raw = out_dir / "_work"
    (raw / "pdb").mkdir(parents=True, exist_ok=True)

    for prot, _ in read_data_list(args.input_fasta):
        src = Path(args.input_pdbpath) / f"{prot}.pdb"
        if src.exists():
            shutil.copy2(src, raw / "pdb" / src.name)
    shutil.copy2(args.input_fasta, raw / "protein.fa")
    shutil.copy2(args.input_ligand, raw / "smiles.txt")

    extract_dssp(raw / "pdb", raw / "dssp", tool_dir / "mkdssp")
    extract_pos(raw / "pdb", raw / "pos", tool_dir / "msms")
    ensure_ankh_embeddings(raw / "protein.fa", Path(args.root) / args.dataset / "ankh", raw / "ankh", Path(pretrain_path["ankh_path"]), device_str)
    ensure_molformer_embeddings(raw / "smiles.txt", raw / "ligand.pkl", Path(pretrain_path["molformer_path"]), device_str)
    if args.pose_root and not (raw / "pose").exists():
        shutil.copytree(args.pose_root, raw / "pose")
    if args.conservation_dir and not (raw / "conservation_reweight").exists():
        shutil.copytree(args.conservation_dir, raw / "conservation_reweight")

    tables = {}
    for exp in VARIANT_NAMES:
        mdir = Path(args.root) / "Output" / f"{args.dataset}_{VARIANT_PRESETS[exp]['output_suffix']}"
        tables[exp] = _predict_variant(raw, mdir, exp, args.batch, device)

    base = None
    for exp, tbl in tables.items():
        base = tbl if base is None else base.merge(tbl, on=["Protein Name", "Ligand Name"])
    weights = load_fusion_weights(args.fusion_weight_csv)
    seqs = {r.id: str(r.seq) for r in SeqIO.parse(str(raw / "protein.fa"), "fasta")}
    smiles = {l.split()[0]: l.split()[1] for l in (raw / "smiles.txt").read_text(encoding="utf-8", errors="ignore").splitlines() if len(l.split()) >= 2}

    fused = []
    for _, row in base.iterrows():
        s = sum(weights[exp] * np.asarray(row[f"score_{exp}"], dtype=np.float64) for exp in VARIANT_NAMES)
        fused.append(s.astype(float).tolist())

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "Protein Name": base["Protein Name"],
        "Protein Sequence": [seqs[x] for x in base["Protein Name"]],
        "Ligand Name": base["Ligand Name"],
        "Ligand SMILES": [smiles.get(x, "") for x in base["Ligand Name"]],
        "Binding Site Probability": fused,
    }).to_csv(out_dir / "RESULT.csv", index=False)
    shutil.rmtree(raw, ignore_errors=True)
    print(f"Saved {out_dir / 'RESULT.csv'}")


if __name__ == "__main__":
    main()
