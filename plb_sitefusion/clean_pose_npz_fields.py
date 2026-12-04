from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


KEEP_KEYS = {
    "residue_geom_feat",
    "pose_geom_feat",
    "pose_geom_dim",
    "pose_geom_source",
    "ca_xyz",
    "res_keys",
    "interaction_chem_feat",
    "interaction_chem_dim",
    "interaction_chem_names",
    "interaction_chem_source",
    "interaction_chem_res_keys",
    "interaction_chem_available",
}


def clean_file(path: Path, dry_run: bool) -> tuple[str, list[str]]:
    obj = np.load(path, allow_pickle=True)
    data = {key: obj[key] for key in obj.files if key in KEEP_KEYS}
    removed = [key for key in obj.files if key not in KEEP_KEYS]
    obj.close()

    if not removed:
        return "skip_clean", removed

    if "pose_geom_feat" not in data and "residue_geom_feat" in data:
        data["pose_geom_feat"] = data["residue_geom_feat"]
    if "residue_geom_feat" not in data and "pose_geom_feat" in data:
        data["residue_geom_feat"] = data["pose_geom_feat"]

    if not dry_run:
        np.savez_compressed(path, **data)
    return "ok", removed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Remove failed experimental fields from PLB-SiteFusion pose feature files."
    )
    parser.add_argument("--pose_root", required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "validation", "valid", "test"])
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    root = Path(args.pose_root)
    stats: dict[str, int] = {}
    for split in args.splits:
        split_dir = root / split
        if not split_dir.exists():
            continue
        for path in sorted(split_dir.glob("*/*_posefeat.npz")):
            try:
                status, removed = clean_file(path, dry_run=args.dry_run)
            except Exception as exc:
                status = "fail"
                removed = [repr(exc)]
            stats[status] = stats.get(status, 0) + 1
            if status in {"ok", "fail"}:
                print(
                    f"[{status.upper()}] split={split} sample={path.parent.name} "
                    f"removed={','.join(removed[:12])}",
                    flush=True,
                )
    print(f"stats={stats}", flush=True)


if __name__ == "__main__":
    main()
