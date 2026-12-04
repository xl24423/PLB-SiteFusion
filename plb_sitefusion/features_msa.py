"""MMseqs2 A3M splitting and 8D residue-level MSA conservation feature extraction."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AA20)}
CONSERVATION_NAMES = np.asarray([
    "conservation_score",
    "entropy_norm",
    "gap_frequency",
    "effective_depth_norm",
    "max_aa_frequency",
    "query_aa_frequency",
    "unique_aa_fraction",
    "conservation_available_flag",
], dtype=str)


def read_label_sequences(path: Path) -> Dict[str, str]:
    seqs: Dict[str, str] = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = [line.strip() for line in f if line.strip()]
    i = 0
    while i + 2 < len(lines):
        if lines[i].startswith(">"):
            fields = lines[i][1:].split()
            if fields:
                seqs.setdefault(fields[0], lines[i + 1].upper())
            i += 3
        else:
            i += 1
    return seqs


def read_fasta(path: Path) -> List[Tuple[str, str]]:
    records, name, chunks = [], None, []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    records.append((name, "".join(chunks)))
                name, chunks = line[1:].strip(), []
            else:
                chunks.append(line)
    if name is not None:
        records.append((name, "".join(chunks)))
    return records


def split_all_a3m(all_a3m: Path, query_fasta_dir: Path, out_dir: Path) -> int:
    query_ids = {p.stem for p in list(query_fasta_dir.glob("*.fa")) + list(query_fasta_dir.glob("*.fasta"))}
    if not query_ids:
        raise RuntimeError(f"No .fa/.fasta files found in {query_fasta_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    written, current, buf = 0, None, []
    with open(all_a3m, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.replace("\x00", "")
            hid = line[1:].strip().split()[0] if line.startswith(">") and line[1:].strip() else None
            if hid in query_ids:
                if current and buf:
                    (out_dir / f"{current}.a3m").write_text("".join(buf), encoding="utf-8")
                    written += 1
                current, buf = hid, [line]
            elif current is not None:
                buf.append(line)
    if current and buf:
        (out_dir / f"{current}.a3m").write_text("".join(buf), encoding="utf-8")
        written += 1
    return written


def align_msa_to_query(records: Sequence[Tuple[str, str]], query_seq: str, protein: str) -> List[str]:
    if not records:
        raise ValueError(f"{protein}: empty MSA")
    query_seq = query_seq.upper()
    cleaned = ["".join(ch for ch in seq if not ch.islower() and ch != ".").upper() for _, seq in records]
    query_aln = cleaned[0]
    cols = [i for i, aa in enumerate(query_aln) if aa != "-"]
    if len(cols) != len(query_seq):
        match = next((s for s in cleaned if s.replace("-", "") == query_seq), None)
        if match is None:
            raise ValueError(f"{protein}: cannot align MSA length {len(cols)} to query length {len(query_seq)}")
        query_aln = match
        cols = [i for i, aa in enumerate(query_aln) if aa != "-"]

    width = len(query_aln)
    aligned = []
    for seq in cleaned:
        s = (seq + "-" * max(0, width - len(seq)))[:width]
        row = "".join(s[i] for i in cols)
        if len(row) == len(query_seq):
            aligned.append(row)
    if not aligned:
        raise ValueError(f"{protein}: no aligned rows")
    return aligned


def compute_sequence_weights(rows: Sequence[str], threshold: float = 0.8) -> np.ndarray:
    n = len(rows)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    arr = np.asarray([list(r) for r in rows])
    weights = np.ones(n, dtype=np.float32)
    for i in range(n):
        valid_i = arr[i] != "-"
        denom = max(float(valid_i.sum()), 1.0)
        sim = 0
        for j in range(n):
            valid = valid_i & (arr[j] != "-")
            if valid.any() and float((arr[i][valid] == arr[j][valid]).sum()) / denom >= threshold:
                sim += 1
        weights[i] = 1.0 / max(sim, 1)
    return (weights * (float(n) / max(float(weights.sum()), 1e-6))).astype(np.float32)


def make_conservation_feat(aligned_rows: Sequence[str], query_seq: str, use_reweight: bool = True, max_msa_rows: int = 512) -> np.ndarray:
    rows = list(aligned_rows[:max_msa_rows]) if max_msa_rows > 0 else list(aligned_rows)
    n = len(query_seq)
    counts = np.zeros((n, 20), dtype=np.float32)
    gaps = np.zeros(n, dtype=np.float32)
    total = np.zeros(n, dtype=np.float32)
    weights = compute_sequence_weights(rows) if use_reweight else np.ones(len(rows), dtype=np.float32)

    for row, w in zip(rows, weights):
        for i, aa in enumerate(row[:n]):
            total[i] += w
            if aa == "-":
                gaps[i] += w
            elif aa in AA_TO_IDX:
                counts[i, AA_TO_IDX[aa]] += w

    non_gap = counts.sum(axis=-1)
    probs = counts / np.maximum(non_gap[:, None], 1.0)
    entropy_norm = -(probs * np.log(np.maximum(probs, 1e-8))).sum(axis=-1) / np.log(20.0)
    query_freq = np.array([probs[i, AA_TO_IDX[aa]] if aa in AA_TO_IDX else 0.0 for i, aa in enumerate(query_seq.upper())], dtype=np.float32)

    feat = np.stack([
        1.0 - entropy_norm,
        entropy_norm,
        gaps / np.maximum(total, 1.0),
        np.log1p(non_gap) / np.log1p(10000.0),
        probs.max(axis=-1),
        query_freq,
        (counts > 0).sum(axis=-1).astype(np.float32) / 20.0,
        (total > 0).astype(np.float32),
    ], axis=-1).astype(np.float32)
    feat[~np.isfinite(feat)] = 0.0
    return feat


def _find_msa(msa_dir: Path, split: str, protein: str) -> Optional[Path]:
    for ext in (".a3m", ".fa", ".fasta", ".aln"):
        for p in (msa_dir / f"{protein}{ext}", msa_dir / split / f"{protein}{ext}", msa_dir / split / protein / f"{protein}{ext}"):
            if p.exists():
                return p
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute 8D MSA conservation features for PLB-SiteFusion.")
    parser.add_argument("--train_file", default="")
    parser.add_argument("--valid_file", default="")
    parser.add_argument("--test_file", default="")
    parser.add_argument("--msa_dir", default="")
    parser.add_argument("--out_root", default="")
    parser.add_argument("--split_all_a3m", default="", help="Optional concatenated MMseqs all.a3m file to split first.")
    parser.add_argument("--query_fasta_dir", default="", help="Per-protein query FASTA dir (used with --split_all_a3m).")
    parser.add_argument("--max_msa_rows", type=int, default=512)
    parser.add_argument("--no_reweight", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.split_all_a3m:
        n = split_all_a3m(Path(args.split_all_a3m), Path(args.query_fasta_dir), Path(args.msa_dir))
        print(f"Split {n} A3M files into {args.msa_dir}", flush=True)

    if not args.msa_dir or not args.out_root:
        return
    msa_dir, out_root = Path(args.msa_dir), Path(args.out_root)
    splits = [("train", args.train_file), ("valid", args.valid_file), ("test", args.test_file)]
    for split, path in splits:
        if not path or not Path(path).exists():
            continue
        ok, miss = 0, 0
        for protein, seq in sorted(read_label_sequences(Path(path)).items()):
            out_path = out_root / split / protein / f"{protein}_consfeat.npz"
            if out_path.exists() and not args.force:
                continue
            msa_path = _find_msa(msa_dir, split, protein)
            if msa_path is None:
                miss += 1
                continue
            aligned = align_msa_to_query(read_fasta(msa_path), seq, protein)
            feat = make_conservation_feat(aligned, seq, use_reweight=not args.no_reweight, max_msa_rows=args.max_msa_rows)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out_path, conservation_feat=feat, conservation_names=CONSERVATION_NAMES)
            ok += 1
        print(f"[{split}] ok={ok} missing_msa={miss}", flush=True)


if __name__ == "__main__":
    main()
