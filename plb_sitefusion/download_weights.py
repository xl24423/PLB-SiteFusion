"""Download pretrained Ankh-large, MolFormer-XL, and optional ESMFold weights from Hugging Face."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import snapshot_download

DEFAULT_TOOLS_DIR = Path(os.environ.get("PLB_SITEFUSION_TOOLS_DIR", Path(__file__).resolve().parents[1] / "tools"))
REPOS = {
    "ankh-large": "ElnaggarLab/ankh-large",
    "MoLFormer-XL-both-10pct": "ibm/MoLFormer-XL-both-10pct",
    "esmfold_v1": "facebook/esmfold_v1",
}


def download_all_weights(outpath: Path = DEFAULT_TOOLS_DIR, endpoint: str | None = None, include_esmfold: bool = False) -> None:
    endpoint = endpoint or os.environ.get("HF_MIRROR", "https://huggingface.co/")
    targets = ["ankh-large", "MoLFormer-XL-both-10pct"] + (["esmfold_v1"] if include_esmfold else [])
    for folder in targets:
        snapshot_download(repo_id=REPOS[folder], local_dir=str(outpath / folder), allow_patterns="*", endpoint=endpoint)
    print("Downloaded pretrained weights to:", outpath)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download pretrained weights for PLB-SiteFusion.")
    parser.add_argument("-o", "--outpath", default=str(DEFAULT_TOOLS_DIR))
    parser.add_argument("-e", "--endpoint", default=os.environ.get("HF_MIRROR", "https://huggingface.co/"))
    parser.add_argument("--include-esmfold", action="store_true", help="Also download ESMFold weights.")
    args = parser.parse_args()
    download_all_weights(Path(args.outpath), endpoint=args.endpoint, include_esmfold=args.include_esmfold)


if __name__ == "__main__":
    main()
