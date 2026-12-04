from __future__ import annotations

import argparse
import gzip
import shutil
import subprocess
import sys
from pathlib import Path


def run(cmd):
    print(" ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, check=True)


def read_prediction_fasta(path: Path):
    records = []
    name = None
    chunks = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    records.append((name, "".join(chunks)))
                name = line[1:].strip()
                chunks = []
            else:
                chunks.append(line)
    if name is not None:
        records.append((name, "".join(chunks)))
    return records


def write_dummy_label_fasta(records, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for header, seq in records:
            f.write(">" + header + "\n")
            f.write(seq + "\n")
            f.write("0" * len(seq) + "\n")


def has_a3m(path: Path) -> bool:
    return path.exists() and any(path.rglob("*.a3m"))


def build_conservation(example_dir: Path, threads: int, mmseqs_db_dir: Path, download_db: bool):
    fasta = example_dir / "protein.fa"
    records = read_prediction_fasta(fasta)
    tmp = example_dir / "_tmp_conservation"
    cons = example_dir / "conservation_reweight"
    msa = tmp / "msa"
    query = tmp / "query_fasta"
    label = tmp / "label.fa"
    all_a3m = tmp / "all.a3m"

    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    write_dummy_label_fasta(records, label)

    base = [
        sys.executable,
        "scripts/msa2conservation_feat.py",
        "--train_file",
        str(label),
        "--valid_file",
        str(label),
        "--test_file",
        str(label),
        "--out_root",
        str(cons),
    ]
    run(base + ["--write_query_fastas", str(query)])

    existing_msa = example_dir / "msa"
    existing_all_a3m = example_dir / "all.a3m"
    if has_a3m(existing_msa):
        msa_input = existing_msa
    elif existing_all_a3m.exists():
        run(
            [
                sys.executable,
                "scripts/split_mmseqs_all_a3m.py",
                "--all_a3m",
                str(existing_all_a3m),
                "--query_fasta_dir",
                str(query),
                "--out_dir",
                str(msa),
            ]
        )
        msa_input = msa
    else:
        if shutil.which("mmseqs") is None:
            print("skip conservation: mmseqs is not installed and no example/msa or example/all.a3m was found")
            shutil.rmtree(tmp, ignore_errors=True)
            return
        db_dir = mmseqs_db_dir
        gz = db_dir / "uniref50.fasta.gz"
        fa = db_dir / "uniref50.fasta"
        db = db_dir / "uniref50_db"
        query_all = tmp / "all_queries.fa"
        query_db = tmp / "query_db"
        result_db = tmp / "result_db"
        db_dir.mkdir(parents=True, exist_ok=True)

        if not Path(str(db) + ".dbtype").exists():
            if not fa.exists():
                if not gz.exists():
                    if not download_db:
                        print("skip conservation: missing shared UniRef50 db:", db_dir)
                        print("rerun with --download_db, or prepare example/msa / example/all.a3m")
                        shutil.rmtree(tmp, ignore_errors=True)
                        return
                    run(
                        [
                            "wget",
                            "-c",
                            "https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref50/uniref50.fasta.gz",
                            "-O",
                            str(gz),
                        ]
                    )
                with gzip.open(gz, "rb") as fin, open(fa, "wb") as fout:
                    shutil.copyfileobj(fin, fout)
            run(["mmseqs", "createdb", str(fa), str(db)])
            run(["mmseqs", "createindex", str(db), str(tmp), "--threads", str(threads)])

        with open(query_all, "w", encoding="utf-8") as out:
            for p in sorted(query.glob("*.fa")):
                out.write(p.read_text(encoding="utf-8"))
        run(["mmseqs", "createdb", str(query_all), str(query_db)])
        run(
            [
                "mmseqs",
                "search",
                str(query_db),
                str(db),
                str(result_db),
                str(tmp),
                "--threads",
                str(threads),
                "-s",
                "5.7",
                "--max-seqs",
                "512",
            ]
        )
        run(["mmseqs", "result2msa", str(query_db), str(db), str(result_db), str(all_a3m), "--msa-format-mode", "6"])
        run(
            [
                sys.executable,
                "scripts/split_mmseqs_all_a3m.py",
                "--all_a3m",
                str(all_a3m),
                "--query_fasta_dir",
                str(query),
                "--out_dir",
                str(msa),
            ]
        )
        msa_input = msa

    run(base + ["--msa_dir", str(msa_input), "--max_msa_rows", "512", "--reweight", "--force"])
    shutil.rmtree(tmp, ignore_errors=True)
    print("saved conservation:", cons)


def prepare_pose(example_dir: Path):
    pose = example_dir / "pose"
    pdb = example_dir / "pdb"
    pose.mkdir(parents=True, exist_ok=True)
    if not any(pose.rglob("*.pdbqt")) and not any(pose.rglob("*posefeat.npz")):
        print("skip pose: put docking pdbqt or posefeat npz under", pose)
        return
    run(
        [
            sys.executable,
            "scripts/pose2resfeat.py",
            "--pose_root",
            str(pose),
            "--pdb_dir",
            str(pdb),
            "--top_k_pose",
            "5",
            "--no_backup",
        ]
    )
    print("saved pose:", pose)


def main():
    parser = argparse.ArgumentParser(description="Prepare example pose/conservation sidecar features.")
    parser.add_argument("--example_dir", default="example")
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--mmseqs_db", default="")
    parser.add_argument("--download_db", action="store_true")
    parser.add_argument("--skip_conservation", action="store_true")
    parser.add_argument("--skip_pose", action="store_true")
    args = parser.parse_args()

    example_dir = Path(args.example_dir).resolve()
    default_root = example_dir.parents[1] if len(example_dir.parents) > 1 else example_dir.parent
    mmseqs_db = Path(args.mmseqs_db).resolve() if args.mmseqs_db else default_root / "mmseqs_db"
    if not args.skip_conservation:
        build_conservation(example_dir, args.threads, mmseqs_db, args.download_db)
    if not args.skip_pose:
        prepare_pose(example_dir)


if __name__ == "__main__":
    main()
