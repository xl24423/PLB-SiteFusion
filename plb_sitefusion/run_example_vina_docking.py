from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import numpy as np


def run(cmd):
    print(" ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, check=True)


def run_to_log(cmd, log_file: Path):
    print(" ".join(map(str, cmd)), flush=True)
    proc = subprocess.run(cmd, text=True, capture_output=True)
    log_file.write_text((proc.stdout or "") + (proc.stderr or ""), encoding="utf-8")
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)


def read_fasta_pairs(path: Path):
    pairs = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line.startswith(">"):
                continue
            parts = line[1:].split()
            protein = parts[0]
            ligand = parts[1] if len(parts) > 1 else protein
            pairs.append((protein, ligand))
    return pairs


def read_label_pairs(label_root: Path):
    if not label_root.exists():
        return []

    def collect(paths, infer_from_file_stem):
        out = []
        for path in paths:
            if not path.exists() or path.name.endswith(".bak"):
                continue
            default_ligand = path.stem
            with open(path, encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line.startswith(">"):
                        continue
                    parts = line[1:].split()
                    if not parts:
                        continue
                    if len(parts) > 1:
                        out.append((parts[0], parts[1]))
                    elif infer_from_file_stem and default_ligand not in {"train", "validation", "valid", "test"}:
                        out.append((parts[0], default_ligand))
        return out

    split_files = [
        label_root / "train" / "train.fa",
        label_root / "validation" / "validation.fa",
        label_root / "valid" / "valid.fa",
        label_root / "test" / "test.fa",
    ]
    pairs = collect(split_files, infer_from_file_stem=False)
    if not pairs:
        pairs = collect(sorted(label_root.rglob("*.fa")), infer_from_file_stem=True)

    deduped = []
    seen = set()
    for pair in pairs:
        if pair in seen:
            continue
        deduped.append(pair)
        seen.add(pair)
    return deduped

def read_smiles(path: Path):
    out = {}
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            if len(parts) == 2:
                out[parts[0]] = parts[1]
    return out


def pdb_box(pdb_file: Path, padding: float, max_box_size: float):
    xyz = []
    with open(pdb_file, encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            try:
                xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            except ValueError:
                continue
    arr = np.asarray(xyz, dtype=np.float32)
    if arr.size == 0:
        raise RuntimeError(f"no atoms found in {pdb_file}")
    lo = arr.min(axis=0)
    hi = arr.max(axis=0)
    center = (lo + hi) / 2.0
    size = np.maximum(hi - lo + float(padding) * 2.0, 16.0)
    if max_box_size > 0:
        size = np.minimum(size, float(max_box_size))
    return center, size


def main():
    parser = argparse.ArgumentParser(description="Run blind Vina docking for PLB-SiteFusion example inputs.")
    parser.add_argument("--example_dir", default="example")
    parser.add_argument("--pdb_dir", default="")
    parser.add_argument("--exhaustiveness", type=int, default=8)
    parser.add_argument("--num_modes", type=int, default=5)
    parser.add_argument("--padding", type=float, default=8.0)
    parser.add_argument("--max_box_size", type=float, default=28.0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if shutil.which("obabel") is None:
        raise RuntimeError("missing obabel. Install with: conda install -c conda-forge openbabel")
    if shutil.which("vina") is None:
        raise RuntimeError("missing vina. Install with: conda install -c conda-forge vina")

    example = Path(args.example_dir).resolve()
    pdb_dir = Path(args.pdb_dir).resolve() if args.pdb_dir else example / "pdb"
    if not pdb_dir.exists():
        alt = example / "source_pdb"
        if alt.exists():
            pdb_dir = alt
    pose_dir = example / "pose"
    pose_dir.mkdir(parents=True, exist_ok=True)

    pairs = read_label_pairs(example / "label") or read_fasta_pairs(example / "protein.fa")
    smiles = read_smiles(example / "smiles.txt")

    for protein, ligand in pairs:
        pdb = pdb_dir / f"{protein}.pdb"
        if not pdb.exists():
            print("skip missing pdb:", pdb)
            continue
        if ligand not in smiles:
            print("skip missing smiles:", ligand)
            continue

        out_dir = pose_dir / protein
        out_dir.mkdir(parents=True, exist_ok=True)
        receptor = out_dir / f"{protein}_receptor.pdbqt"
        ligand_pdbqt = out_dir / f"{protein}_{ligand}_ligand.pdbqt"
        ligand_smi = out_dir / f"{protein}_{ligand}.smi"
        docked = out_dir / f"{protein}_out.pdbqt"
        posefeat = out_dir / f"{protein}_posefeat.npz"
        log = out_dir / f"{protein}_vina.log"

        if (posefeat.exists() or docked.exists()) and not args.force:
            print("skip existing:", posefeat if posefeat.exists() else docked)
            continue

        ligand_smi.write_text(smiles[ligand] + "\t" + ligand + "\n", encoding="utf-8")
        run(["obabel", "-ipdb", str(pdb), "-opdbqt", "-O", str(receptor), "-xr"])
        run(["obabel", "-ismi", str(ligand_smi), "-opdbqt", "-O", str(ligand_pdbqt), "--gen3d"])

        center, size = pdb_box(pdb, args.padding, args.max_box_size)
        cmd = [
            "vina",
            "--receptor",
            str(receptor),
            "--ligand",
            str(ligand_pdbqt),
            "--center_x",
            f"{center[0]:.3f}",
            "--center_y",
            f"{center[1]:.3f}",
            "--center_z",
            f"{center[2]:.3f}",
            "--size_x",
            f"{size[0]:.3f}",
            "--size_y",
            f"{size[1]:.3f}",
            "--size_z",
            f"{size[2]:.3f}",
            "--exhaustiveness",
            str(args.exhaustiveness),
            "--num_modes",
            str(args.num_modes),
            "--out",
            str(docked),
        ]
        try:
            run_to_log(cmd, log)
        except subprocess.CalledProcessError:
            print("dock failed:", protein, ligand)
            print("see:", log)
            continue
        print("saved:", docked)


if __name__ == "__main__":
    main()
