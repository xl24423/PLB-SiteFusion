from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import dataset, nn_config, root_path
from .train import build_model, forward_with_extra, make_dataset, move_batch_to_device, unpack_batch
from .utils import readDataList


DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def safe_aupr(y, score):
    y = np.asarray(y, dtype=int)
    return float("nan") if y.sum() == 0 else float(average_precision_score(y, score))


def safe_auc(y, score):
    y = np.asarray(y, dtype=int)
    return float("nan") if np.unique(y).size < 2 else float(roc_auc_score(y, score))


def label_files(split: str):
    split = "validation" if split == "valid" else split
    key = {"train": "train_file", "validation": "valid_file", "test": "test_file"}.get(split)
    if key and Path(nn_config[key]).exists():
        return [Path(nn_config[key])]
    label_dir = Path(root_path) / dataset / "label" / split
    files = sorted(label_dir.glob("*.fa"))
    if not files:
        raise FileNotFoundError(f"No label files found for split={split}: {label_dir}")
    return files


def normalize_state_dict(state):
    if any(k.startswith("module.") for k in state):
        return {k.replace("module.", "", 1): v for k, v in state.items()}
    return state


def load_models(model_dir: Path, folds: int | None = None):
    ckpts = sorted(model_dir.glob("fold*.ckpt"))
    if folds is not None:
        ckpts = ckpts[:folds]
    if not ckpts:
        raise FileNotFoundError(f"No fold*.ckpt checkpoints found in {model_dir}")
    models = []
    for ckpt in ckpts:
        model = build_model().to(DEVICE)
        state = normalize_state_dict(torch.load(ckpt, map_location=DEVICE))
        incompatible = model.load_state_dict(state, strict=False)
        if incompatible.missing_keys:
            print(f"[WARN] missing keys in {ckpt.name}: {incompatible.missing_keys}")
        if incompatible.unexpected_keys:
            print(f"[WARN] ignored unexpected keys in {ckpt.name}: {incompatible.unexpected_keys}")
        model.eval()
        models.append(model)
    return models


def predict_one_sample(models, data, index):
    item = data[index]
    if item is None:
        return None
    batch = unpack_batch(data.collate_fn([item]))
    if batch is None:
        return None
    rfeat, ligand, xyz, pose_feat, cons_feat, mask, y_true = move_batch_to_device(batch, DEVICE)
    probs = []
    with torch.no_grad():
        for model in models:
            logits = forward_with_extra(
                model,
                rfeat,
                ligand,
                xyz,
                mask,
                pose_geom_feat=pose_feat,
                conservation_feat=cons_feat,
            )
            probs.append(torch.sigmoid(logits))
    score = torch.stack(probs, dim=0).mean(dim=0)[0]
    n_res = int(mask[0].sum().item())
    return (
        y_true[0, :n_res].detach().cpu().numpy().astype(int),
        score[:n_res].detach().cpu().numpy().astype(float),
    )


def residue_predictions(models, files):
    rows = []
    for label_file in files:
        names = readDataList(str(label_file), skew=1)
        data = make_dataset(names, str(label_file))
        for idx, (protein, ligand) in enumerate(data.name_list):
            pred = predict_one_sample(models, data, idx)
            if pred is None:
                continue
            y_true, score = pred
            for res_idx, (label, value) in enumerate(zip(y_true, score), start=1):
                rows.append(
                    {
                        "protein": protein,
                        "ligand": ligand,
                        "res_idx1": res_idx,
                        "label": int(label),
                        "score_full": float(value),
                        "label_file": label_file.name,
                    }
                )
    if not rows:
        raise RuntimeError("No valid residues were evaluated.")
    return pd.DataFrame(rows)


def metric_rows(df: pd.DataFrame):
    rows = []
    y = df["label"].to_numpy()
    score = df["score_full"].to_numpy()
    rows.append(
        {
            "group": "global",
            "ligand": "ALL",
            "n_res": int(len(df)),
            "n_pos": int(y.sum()),
            "aupr": safe_aupr(y, score),
            "auc": safe_auc(y, score),
        }
    )
    for ligand, group in df.groupby("ligand"):
        y = group["label"].to_numpy()
        score = group["score_full"].to_numpy()
        rows.append(
            {
                "group": "ligand",
                "ligand": ligand,
                "n_res": int(len(group)),
                "n_pos": int(y.sum()),
                "aupr": safe_aupr(y, score),
                "auc": safe_auc(y, score),
            }
        )
    return rows


def main():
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

    files = [Path(x) for x in args.label_file] if args.label_file else label_files(args.split)
    models = load_models(model_dir, folds=args.folds or None)
    df = residue_predictions(models, files)
    df.to_csv(out_dir / "residue_predictions.csv.gz", index=False, compression="gzip")
    metrics = pd.DataFrame(metric_rows(df))
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
