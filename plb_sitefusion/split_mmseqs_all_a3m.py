from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set


def read_query_ids(query_fasta_dir: Path) -> Set[str]:
    ids = set()
    for path in sorted(query_fasta_dir.glob("*.fa")):
        ids.add(path.stem)
    for path in sorted(query_fasta_dir.glob("*.fasta")):
        ids.add(path.stem)
    if not ids:
        raise RuntimeError(f"No .fa/.fasta files found in {query_fasta_dir}")
    return ids


def header_id(line: str) -> Optional[str]:
    if not line.startswith(">"):
        return None
    text = line[1:].strip()
    if not text:
        return None
    return text.split()[0]


def flush_block(out_dir: Path, query_id: Optional[str], lines: List[str]) -> bool:
    if query_id is None or not lines:
        return False
    out_path = out_dir / f"{query_id}.a3m"
    with open(out_path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line)
    return True


def split_all_a3m(all_a3m: Path, query_fasta_dir: Path, out_dir: Path, max_blocks: int = 0) -> Dict[str, int]:
    query_ids = read_query_ids(query_fasta_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = {
        "written": 0,
        "query_headers_seen": 0,
        "unknown_query_like_headers": 0,
    }
    current_query = None
    current_lines: List[str] = []

    with open(all_a3m, "r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            # Some result2msa outputs can contain NUL bytes; strip them so the
            # downstream FASTA parser sees normal text.
            line = raw_line.replace("\x00", "")
            hid = header_id(line)
            if hid in query_ids:
                if flush_block(out_dir, current_query, current_lines):
                    stats["written"] += 1
                    if max_blocks > 0 and stats["written"] >= max_blocks:
                        return stats
                current_query = hid
                current_lines = [line]
                stats["query_headers_seen"] += 1
            else:
                if current_query is not None:
                    current_lines.append(line)

    if flush_block(out_dir, current_query, current_lines):
        stats["written"] += 1
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Split a concatenated MMseqs result2msa A3M into per-query A3M files.")
    parser.add_argument("--all_a3m", required=True)
    parser.add_argument("--query_fasta_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--max_blocks", type=int, default=0)
    args = parser.parse_args()

    stats = split_all_a3m(
        all_a3m=Path(args.all_a3m),
        query_fasta_dir=Path(args.query_fasta_dir),
        out_dir=Path(args.out_dir),
        max_blocks=args.max_blocks,
    )
    print(stats)


if __name__ == "__main__":
    main()
