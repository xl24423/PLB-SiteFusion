from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Dict, Iterable

import numpy as np


DEFAULT_RENAME = {
    "interaction_chem_feat_v2": "interaction_chem_feat",
    "interaction_chem_feat_v2_dim": "interaction_chem_dim",
    "interaction_chem_feat_v2_names": "interaction_chem_names",
    "interaction_chem_feat_v2_source": "interaction_chem_source",
    "interaction_chem_feat_v2_res_keys": "interaction_chem_res_keys",
    "pose5_source": "pose_geom_source",
}


def iter_npz(root: Path, pattern: str) -> Iterable[Path]:
    yield from sorted(root.glob(pattern))


def parse_rename_pairs(values) -> Dict[str, str]:
    if not values:
        return dict(DEFAULT_RENAME)
    out = {}
    for item in values:
        if "=" not in item:
            raise ValueError(f"Bad rename pair {item!r}; expected old=new")
        old, new = item.split("=", 1)
        old, new = old.strip(), new.strip()
        if not old or not new:
            raise ValueError(f"Bad rename pair {item!r}; expected old=new")
        out[old] = new
    return out


def rewrite_one(path: Path, rename_map: Dict[str, str], apply: bool, backup: bool, backup_suffix: str):
    obj = np.load(path, allow_pickle=True)
    if not isinstance(obj, np.lib.npyio.NpzFile):
        return False, []

    hits = [(old, new) for old, new in rename_map.items() if old in obj.files]
    if not hits:
        return False, []

    if not apply:
        return True, hits

    data = {}
    for key in obj.files:
        if key in rename_map:
            new_key = rename_map[key]
            if new_key in obj.files and new_key not in rename_map:
                # Destination already exists. Keep the destination value and
                # drop the old key to converge to clean names.
                continue
            data[new_key] = obj[key]
        else:
            data[key] = obj[key]

    if backup:
        backup_path = Path(str(path) + backup_suffix)
        if not backup_path.exists():
            shutil.copy2(path, backup_path)
    np.savez_compressed(path, **data)
    return True, hits


def main() -> None:
    parser = argparse.ArgumentParser(description="Rename keys inside .npz files with backup.")
    parser.add_argument("--root", required=True)
    parser.add_argument("--pattern", default="*/*/*_posefeat.npz")
    parser.add_argument("--rename", nargs="*", default=None, help="Pairs like old=new. Uses the default PLB-SiteFusion pose-feature key map when omitted.")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--backup", action="store_true", help="Write .bak files before modifying npz files.")
    parser.add_argument("--backup_suffix", default=".before_rename_keys.bak")
    parser.add_argument("--max_print", type=int, default=50)
    args = parser.parse_args()

    root = Path(args.root)
    rename_map = parse_rename_pairs(args.rename)
    checked, affected = 0, 0
    counts = {old: 0 for old in rename_map}
    printed = 0

    for path in iter_npz(root, args.pattern):
        checked += 1
        changed, hits = rewrite_one(path, rename_map, args.apply, args.backup, args.backup_suffix)
        if not changed:
            continue
        affected += 1
        for old, _new in hits:
            counts[old] = counts.get(old, 0) + 1
        if printed < args.max_print:
            tag = "RENAMED" if args.apply else "DRY_RUN"
            print(f"[{tag}] {path} rename={hits}", flush=True)
            printed += 1

    print("=" * 80)
    print(f"mode={'apply' if args.apply else 'dry-run'}")
    print(f"root={root}")
    print(f"pattern={args.pattern}")
    print(f"rename_map={rename_map}")
    print(f"checked={checked}")
    print(f"affected={affected}")
    print(f"counts={counts}")
    print("=" * 80)


if __name__ == "__main__":
    main()
