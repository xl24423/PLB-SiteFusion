"""Validation-guided probability fusion for PLB-SiteFusion model variants."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .dataset import cal_eval

KEY = ["protein", "ligand", "res_idx1"]
LIGAND_ORDER = ["CA", "MN", "ZN", "HEM", "MG", "ATP"]


def _safe_ap(y, score) -> float:
    y = np.asarray(y)
    return float("nan") if y.sum() <= 0 else float(average_precision_score(y, score))


def _safe_auc(y, score) -> float:
    y = np.asarray(y)
    return float("nan") if len(np.unique(y)) < 2 else float(roc_auc_score(y, score))


def merge_preds(specs: list[str]) -> tuple[list[str], pd.DataFrame]:
    merged, names = None, []
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"Expected name=path, got {spec!r}")
        name, path = spec.split("=", 1)
        names.append(name)
        df = pd.read_csv(path, compression="gzip" if path.endswith(".gz") else None, usecols=KEY + ["label", "score_full"], keep_default_na=False)
        df = df.rename(columns={"score_full": f"score_{name}"})
        merged = df if merged is None else merged.merge(df.drop(columns=["label"]), on=KEY, how="inner")
    score_cols = [f"score_{n}" for n in names]
    scores = merged[score_cols].apply(pd.to_numeric, errors="coerce")
    mask = np.isfinite(scores.to_numpy(dtype=np.float64)).all(axis=1)
    merged = merged.loc[mask].copy()
    merged[score_cols] = scores.loc[mask].astype(np.float32)
    return names, merged


def weight_grid(n: int, step: float):
    units = int(round(1.0 / step))
    for parts in product(range(units + 1), repeat=n):
        if sum(parts) == units:
            yield [p / units for p in parts]


def weighted_score(df: pd.DataFrame, names: list[str], weights: list[float]) -> np.ndarray:
    score = np.zeros(len(df), dtype=np.float64)
    for name, w in zip(names, weights):
        score += float(w) * df[f"score_{name}"].to_numpy(dtype=np.float64)
    return score


def cmd_sweep(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names, df = merge_preds(args.pred)
    y = df["label"].to_numpy()
    rows = []
    for weights in weight_grid(len(names), args.step):
        s = weighted_score(df, names, weights)
        row = {f"w_{n}": float(w) for n, w in zip(names, weights)}
        row.update({"aupr": _safe_ap(y, s), "auc": _safe_auc(y, s)})
        rows.append(row)
    result = pd.DataFrame(rows).sort_values("aupr", ascending=False)
    result.to_csv(out / "global_weight_sweep.csv", index=False)
    print(result.head(10).to_string(index=False))


def cmd_eval_best(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    best = pd.read_csv(args.sweep).sort_values("aupr", ascending=False).iloc[0]
    names, df = merge_preds(args.pred)
    weights = [float(best[f"w_{n}"]) for n in names]
    df["score_ensemble"] = weighted_score(df, names, weights)

    y = df["label"].to_numpy()
    w_cols = {f"w_{n}": float(w) for n, w in zip(names, weights)}
    rows = [{"group": "global", "ligand": "ALL", "n_res": int(len(df)), "n_pos": int(y.sum()), "aupr": _safe_ap(y, df["score_ensemble"]), "auc": _safe_auc(y, df["score_ensemble"]), "valid_best_aupr": float(best["aupr"]), **w_cols}]
    for lig, grp in df.groupby("ligand"):
        yy = grp["label"].to_numpy()
        rows.append({"group": "ligand", "ligand": lig, "n_res": int(len(grp)), "n_pos": int(yy.sum()), "aupr": _safe_ap(yy, grp["score_ensemble"]), "auc": _safe_auc(yy, grp["score_ensemble"]), "valid_best_aupr": float(best["aupr"]), **w_cols})

    pd.DataFrame([best]).to_csv(out / "selected_validation_weight.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "ensemble_metrics.csv", index=False)
    df.to_csv(out / "ensemble_residue_predictions.csv.gz", index=False, compression="gzip")
    print(pd.DataFrame(rows).to_string(index=False))


def cmd_to_test_csv(args) -> None:
    df = pd.read_csv(args.pred, compression="gzip" if args.pred.endswith(".gz") else None, keep_default_na=False)
    df["ligand"] = df["ligand"].astype(str)
    score_col = args.score_col or ("score_ensemble" if "score_ensemble" in df.columns else "score_full")
    rows = []
    for lig in LIGAND_ORDER + [x for x in sorted(df["ligand"].unique()) if x not in LIGAND_ORDER]:
        grp = df[df["ligand"] == lig]
        if not grp.empty:
            rows.append({"ligand": lig, **cal_eval(grp["label"], grp[score_col], args.threshold)})
    rows.append({"ligand": "test", **cal_eval(df["label"], df[score_col], args.threshold)})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows, columns=["ligand", "Rec", "SPE", "Acc", "Pre", "F1", "MCC", "AUC", "AUPR"])
    table.to_csv(out, index=False)
    print(table.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="PLB-SiteFusion ensemble utilities.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("sweep", help="Grid-search validation fusion weights.")
    p.add_argument("--pred", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--step", type=float, default=0.05)
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("eval-best", help="Evaluate test predictions using fixed validation weights.")
    p.add_argument("--pred", nargs="+", required=True)
    p.add_argument("--sweep", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_eval_best)

    p = sub.add_parser("to-test-csv", help="Convert residue predictions to a summary CSV.")
    p.add_argument("--pred", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--threshold", type=float, default=0.35)
    p.add_argument("--score-col", default="")
    p.set_defaults(func=cmd_to_test_csv)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
