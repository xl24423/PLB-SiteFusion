from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AA20)}
AA_GROUPS = {
    "hydrophobic": "AVILMFWY",
    "polar": "STNQC",
    "positive": "KRH",
    "negative": "DE",
    "special": "GP",
}

SUMMARY_FEAT_NAMES = [
    "conservation_score",
    "entropy_norm",
    "gap_frequency",
    "effective_depth_norm",
    "max_aa_frequency",
    "query_aa_frequency",
    "unique_aa_fraction",
    "conservation_available_flag",
]

PROFILE_FEAT_NAMES = [f"aa_freq_{aa}" for aa in AA20] + [f"group_freq_{name}" for name in AA_GROUPS]

CONSERVATION_FEAT_NAMES = np.asarray(SUMMARY_FEAT_NAMES, dtype=object)
CONSERVATION_PROFILE_FEAT_NAMES = np.asarray(SUMMARY_FEAT_NAMES + PROFILE_FEAT_NAMES, dtype=object)


def log(msg: str) -> None:
    print(msg, flush=True)


def read_label_sequences(path: Path) -> Dict[str, str]:
    seqs: Dict[str, str] = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = [line.strip() for line in f if line.strip()]
    i = 0
    while i + 2 < len(lines):
        header = lines[i]
        if not header.startswith(">"):
            i += 1
            continue
        fields = header[1:].split()
        if not fields:
            i += 3
            continue
        protein = fields[0]
        seq = lines[i + 1].strip().upper()
        seqs.setdefault(protein, seq)
        i += 3
    return seqs


def read_fasta(path: Path) -> List[Tuple[str, str]]:
    records = []
    name = None
    chunks = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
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
                chunks.append(line.strip())
    if name is not None:
        records.append((name, "".join(chunks)))
    return records


def clean_a3m_sequence(seq: str) -> str:
    # A3M lower-case letters are insertions relative to the match columns.
    return "".join(ch for ch in seq if not ch.islower() and ch != ".").upper()


def find_msa(msa_dir: Path, split: str, protein: str) -> Optional[Path]:
    candidates = [
        msa_dir / f"{protein}.a3m",
        msa_dir / f"{protein}.fa",
        msa_dir / f"{protein}.fasta",
        msa_dir / f"{protein}.aln",
        msa_dir / split / f"{protein}.a3m",
        msa_dir / split / f"{protein}.fa",
        msa_dir / split / f"{protein}.fasta",
        msa_dir / split / protein / f"{protein}.a3m",
        msa_dir / split / protein / f"{protein}.fa",
        msa_dir / split / protein / f"{protein}.fasta",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def align_msa_to_query(records: Sequence[Tuple[str, str]], query_seq: str, protein: str) -> List[str]:
    if not records:
        raise ValueError(f"{protein}: empty MSA")
    query_seq = query_seq.upper()
    cleaned = [(name, clean_a3m_sequence(seq)) for name, seq in records]
    query_aln = cleaned[0][1]
    residue_cols = [i for i, aa in enumerate(query_aln) if aa != "-"]
    ungapped_query = "".join(query_aln[i] for i in residue_cols)

    if len(ungapped_query) != len(query_seq):
        # Some MSA files may not put the query first. Try to find a matching row.
        match_idx = None
        for idx, (_name, seq) in enumerate(cleaned):
            ungapped = seq.replace("-", "")
            if ungapped == query_seq:
                match_idx = idx
                break
        if match_idx is None:
            raise ValueError(
                f"{protein}: cannot align MSA query length to target sequence; "
                f"msa_query_len={len(ungapped_query)} target_len={len(query_seq)}"
            )
        query_aln = cleaned[match_idx][1]
        residue_cols = [i for i, aa in enumerate(query_aln) if aa != "-"]

    width = len(query_aln)
    aligned = []
    for _name, seq in cleaned:
        if len(seq) < width:
            seq = seq + "-" * (width - len(seq))
        elif len(seq) > width:
            seq = seq[:width]
        row = "".join(seq[i] if i < len(seq) else "-" for i in residue_cols)
        if len(row) == len(query_seq):
            aligned.append(row)

    if not aligned:
        raise ValueError(f"{protein}: no aligned MSA rows after projection to query residues")
    return aligned


def compute_sequence_weights(rows: Sequence[str], threshold: float = 0.8) -> np.ndarray:
    n = len(rows)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    arr = np.asarray([list(row) for row in rows])
    weights = np.ones(n, dtype=np.float32)
    for i in range(n):
        aa_i = arr[i]
        valid_i = aa_i != "-"
        denom = max(float(valid_i.sum()), 1.0)
        similar = 0
        for j in range(n):
            aa_j = arr[j]
            valid = valid_i & (aa_j != "-")
            if valid.sum() == 0:
                continue
            identity = float((aa_i[valid] == aa_j[valid]).sum()) / denom
            if identity >= threshold:
                similar += 1
        weights[i] = 1.0 / max(similar, 1)
    weights = weights * (float(n) / max(float(weights.sum()), 1e-6))
    return weights.astype(np.float32)


def make_conservation_feat(
    aligned_rows: Sequence[str],
    query_seq: str,
    use_reweight: bool = False,
    reweight_threshold: float = 0.8,
    max_msa_rows: int = 512,
    include_profile: bool = False,
) -> np.ndarray:
    if max_msa_rows > 0 and len(aligned_rows) > max_msa_rows:
        aligned_rows = list(aligned_rows[:max_msa_rows])
    n = len(query_seq)
    counts = np.zeros((n, 20), dtype=np.float32)
    gaps = np.zeros(n, dtype=np.float32)
    total = np.zeros(n, dtype=np.float32)

    if use_reweight:
        weights = compute_sequence_weights(aligned_rows, threshold=reweight_threshold)
    else:
        weights = np.ones(len(aligned_rows), dtype=np.float32)
    for row, weight in zip(aligned_rows, weights):
        for i, aa in enumerate(row[:n]):
            total[i] += weight
            if aa == "-":
                gaps[i] += weight
            elif aa in AA_TO_IDX:
                counts[i, AA_TO_IDX[aa]] += weight

    non_gap = counts.sum(axis=-1)
    probs = counts / np.maximum(non_gap[:, None], 1.0)
    entropy = -(probs * np.log(np.maximum(probs, 1e-8))).sum(axis=-1)
    entropy_norm = entropy / np.log(20.0)
    conservation = 1.0 - entropy_norm
    gap_frequency = gaps / np.maximum(total, 1.0)
    effective_depth = np.log1p(non_gap) / np.log1p(10000.0)
    max_aa_frequency = probs.max(axis=-1)

    query_freq = np.zeros(n, dtype=np.float32)
    for i, aa in enumerate(query_seq.upper()):
        if aa in AA_TO_IDX:
            query_freq[i] = probs[i, AA_TO_IDX[aa]]

    unique_aa = (counts > 0).sum(axis=-1).astype(np.float32)
    unique_aa_fraction = unique_aa / 20.0
    available = (total > 0).astype(np.float32)
    group_freqs = []
    for residues in AA_GROUPS.values():
        idx = [AA_TO_IDX[aa] for aa in residues]
        group_freqs.append(probs[:, idx].sum(axis=-1))
    group_freq = np.stack(group_freqs, axis=-1).astype(np.float32)

    summary_feat = np.stack([
        conservation,
        entropy_norm,
        gap_frequency,
        effective_depth,
        max_aa_frequency,
        query_freq,
        unique_aa_fraction,
        available,
    ], axis=-1).astype(np.float32)
    if include_profile:
        feat = np.concatenate([summary_feat, probs.astype(np.float32), group_freq], axis=-1)
    else:
        feat = summary_feat
    feat[~np.isfinite(feat)] = 0.0
    return feat


def write_query_fastas(seqs_by_split: Dict[str, Dict[str, str]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    seen = set()
    for _split, seqs in seqs_by_split.items():
        for protein, seq in seqs.items():
            if protein in seen:
                continue
            seen.add(protein)
            with open(out_dir / f"{protein}.fa", "w", encoding="utf-8") as f:
                f.write(f">{protein}\n{seq}\n")
            written += 1
    log(f"[QUERY_FASTA] wrote={written} out_dir={out_dir}")


def process_split(
    split: str,
    seqs: Dict[str, str],
    msa_dir: Path,
    out_root: Path,
    force: bool,
    max_samples: int,
    use_reweight: bool,
    max_msa_rows: int,
    include_profile: bool,
) -> Dict[str, int]:
    stats = {"ok": 0, "skip_existing": 0, "skip_missing_msa": 0, "fail": 0}
    for idx, (protein, seq) in enumerate(sorted(seqs.items())):
        if max_samples > 0 and idx >= max_samples:
            break
        out_dir = out_root / split / protein
        out_path = out_dir / f"{protein}_consfeat.npz"
        if out_path.exists() and not force:
            stats["skip_existing"] += 1
            continue
        msa_path = find_msa(msa_dir, split, protein)
        if msa_path is None:
            stats["skip_missing_msa"] += 1
            continue
        try:
            records = read_fasta(msa_path)
            aligned = align_msa_to_query(records, seq, protein)
            feat = make_conservation_feat(
                aligned,
                seq,
                use_reweight=use_reweight,
                max_msa_rows=max_msa_rows,
                include_profile=include_profile,
            )
            feature_names = CONSERVATION_PROFILE_FEAT_NAMES if include_profile else CONSERVATION_FEAT_NAMES
            out_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                out_path,
                conservation_feat=feat.astype(np.float32),
                conservation_dim=np.asarray([feat.shape[-1]], dtype=np.int64),
                conservation_names=feature_names,
                conservation_source=np.asarray(
                    [f"msa:{msa_path};nseq:{len(aligned)};used:{min(len(aligned), max_msa_rows) if max_msa_rows > 0 else len(aligned)};reweight:{int(use_reweight)}"],
                    dtype=object,
                ),
            )
            stats["ok"] += 1
            log(f"[OK] split={split} protein={protein} shape={feat.shape} nseq={len(aligned)}")
        except Exception as e:
            stats["fail"] += 1
            log(f"[FAIL] split={split} protein={protein} reason={repr(e)}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert A3M/FASTA MSA files to residue conservation sidecar features.")
    parser.add_argument("--train_file", required=True)
    parser.add_argument("--valid_file", required=True)
    parser.add_argument("--test_file", default="")
    parser.add_argument("--msa_dir", default="", help="Directory containing per-protein .a3m/.fa/.fasta files.")
    parser.add_argument("--out_root", required=True)
    parser.add_argument("--write_query_fastas", default="", help="Optional output dir for per-protein query FASTA files.")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--max_msa_rows", type=int, default=512)
    parser.add_argument("--reweight", action="store_true", help="Enable slow sequence reweighting. Default is off.")
    parser.add_argument("--include_profile", action="store_true", help="Append 20 AA frequencies and 5 AA-group frequencies.")
    args = parser.parse_args()

    files = {
        "train": Path(args.train_file),
        "valid": Path(args.valid_file),
    }
    if args.test_file:
        files["test"] = Path(args.test_file)

    seqs_by_split = {split: read_label_sequences(path) for split, path in files.items()}
    for split, seqs in seqs_by_split.items():
        log(f"[READ] split={split} proteins={len(seqs)}")

    if args.write_query_fastas:
        write_query_fastas(seqs_by_split, Path(args.write_query_fastas))

    if not args.msa_dir:
        log("[DONE] no --msa_dir provided; only query FASTA export was requested.")
        return

    out_root = Path(args.out_root)
    msa_dir = Path(args.msa_dir)
    total = {}
    for split, seqs in seqs_by_split.items():
        stats = process_split(
            split,
            seqs,
            msa_dir,
            out_root,
            force=args.force,
            max_samples=args.max_samples,
            use_reweight=args.reweight,
            max_msa_rows=args.max_msa_rows,
            include_profile=args.include_profile,
        )
        total[split] = stats
        log(f"[STATS] split={split} {stats}")
    log("=" * 80)
    log(f"total={total}")
    log("=" * 80)


if __name__ == "__main__":
    main()
