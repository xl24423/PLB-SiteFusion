"""Evaluate a trained PLB-SiteFusion variant and export residue-level predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import dataset, nn_config, root_path
from .dataset import read_data_list
from .train import DEVICE, build_model, make_dataset, move_batch_to_device, unpack_batch


def _safe_aupr(y, score) -> float:
    y = np.asarray(y, dtype=int)
    return float("nan") if y.sum() == 0 else float(average_precision_score(y, score))


def _safe_auc(y, score) -> float:
    y = np.asarray(y, dtype=int)
    return float("nan") if np.unique(y).size < 2 else float(roc_auc_score(y, score))


def resolve_label_files(split: str) -> list[Path]:
    split = "validation" if split == "valid" else split
    key = {"train": "train_file", "validation": "valid_file", "test": "test_file"}.get(split)
    if key and Path(nn_config[key]).exists():
        return [Path(nn_config[key])]
    for base in (Path(root_path) / dataset / "label" / split, Path(root_path) / dataset / split):
        files = sorted(base.glob("*.fa")) if base.exists() else []
        if files:
            return files
    raise FileNotFoundError(f"No label files found for split={split} under {Path(root_path) / dataset}")


def load_models(model_dir: Path, folds: int | None = None) -> list[torch.nn.Module]:
    ckpts = sorted(model_dir.glob("fold*.ckpt"))
    if folds:
        ckpts = ckpts[:folds]
    if not ckpts:
        raise FileNotFoundError(f"No fold*.ckpt checkpoints found in {model_dir}")
    models = []
    for ckpt in ckpts:
        model = build_model(DEVICE)
        state = torch.load(ckpt, map_location=DEVICE)
        if any(k.startswith("module.") for k in state):
            state = {k.replace("module.", "", 1): v for k, v in state.items()}
        model.load_state_dict(state, strict=False)
        model.eval()
        models.append(model)
    return models


@torch.no_grad()
def predict_residues(models, files: list[Path]) -> pd.DataFrame:
    rows = []
    for label_file in files:
        names = read_data_list(str(label_file), skew=1)
        data = make_dataset(names, str(label_file))
        for idx, (protein, ligand) in enumerate(data.name_list):
            item = data[idx]
            if item is None:
                continue
            batch = unpack_batch(data.collate_fn([item]))
            if batch is None:
                continue
            rfeat, lig_emb, xyz, pose_feat, cons_feat, mask, y_true = move_batch_to_device(batch, DEVICE)
            probs = [
                torch.sigmoid(m(rfeat, lig_emb, xyz, mask, pose_geom_feat=pose_feat, conservation_feat=cons_feat))
                for m in models
            ]
            score = torch.stack(probs, dim=0).mean(dim=0)[0]
            n_res = int(mask[0].sum().item())
            y_arr = y_true[0, :n_res].detach().cpu().numpy().astype(int)
            s_arr = score[:n_res].detach().cpu().numpy().astype(float)
            for res_idx, (label, val) in enumerate(zip(y_arr, s_arr), start=1):
                rows.append({
                    "protein": protein,
                    "ligand": ligand,
                    "res_idx1": res_idx,
                    "label": int(label),
                    "score_full": float(val),
                    "label_file": label_file.name,
                })
    if not rows:
        raise RuntimeError("No valid residues were evaluated.")
    return pd.DataFrame(rows)


def compute_metrics(df: pd.DataFrame) -> pd.DataFrame:
    y, score = df["label"].to_numpy(), df["score_full"].to_numpy()
    rows = [{"group": "global", "ligand": "ALL", "n_res": int(len(df)), "n_pos": int(y.sum()), "aupr": _safe_aupr(y, score), "auc": _safe_auc(y, score)}]
    for ligand, grp in df.groupby("ligand"):
        yy, ss = grp["label"].to_numpy(), grp["score_full"].to_numpy()
        rows.append({"group": "ligand", "ligand": ligand, "n_res": int(len(grp)), "n_pos": int(yy.sum()), "aupr": _safe_aupr(yy, ss), "auc": _safe_auc(yy, ss)})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PLB-SiteFusion residue-level predictions.")
    parser.add_argument("--split", default="test", choices=["train", "valid", "validation", "test"])
    parser.add_argument("--label-file", action="append", default=[])
    parser.add_argument("--model-dir", default="")
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--folds", type=int, default=0)
    args = parser.parse_args()

    model_dir = Path(args.model_dir) if args.model_dir else Path(root_path) / "Output" / nn_config.get("output_name", dataset)
    out_dir = Path(args.out_dir) if args.out_dir else model_dir / "diagnostics" / f"{args.split}_latest"
    out_dir.mkdir(parents=True, exist_ok=True)

    files = [Path(x) for x in args.label_file] if args.label_file else resolve_label_files(args.split)
    models = load_models(model_dir, folds=args.folds or None)
    df = predict_residues(models, files)
    df.to_csv(out_dir / "residue_predictions.csv.gz", index=False, compression="gzip")
    metrics = compute_metrics(df)
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
