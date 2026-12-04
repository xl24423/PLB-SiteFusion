from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


KEY = ["protein", "ligand", "res_idx1"]
LIGAND_ORDER = ["CA", "MN", "ZN", "HEM", "MG", "ATP"]


def safe_ap(y, score):
    y = np.asarray(y)
    return float("nan") if y.sum() <= 0 else float(average_precision_score(y, score))


def safe_auc(y, score):
    y = np.asarray(y)
    return float("nan") if len(np.unique(y)) < 2 else float(roc_auc_score(y, score))


def parse_pred(spec):
    if "=" not in spec:
        raise ValueError(f"prediction spec must be name=path, got {spec}")
    return spec.split("=", 1)


def load_pred(name, path):
    df = pd.read_csv(
        path,
        compression="gzip" if str(path).endswith(".gz") else None,
        usecols=KEY + ["label", "score_full"],
        keep_default_na=False,
    )
    return df.rename(columns={"score_full": f"score_{name}"})


def merge_preds(specs):
    merged, names = None, []
    for spec in specs:
        name, path = parse_pred(spec)
        names.append(name)
        df = load_pred(name, path)
        merged = df if merged is None else merged.merge(df.drop(columns=["label"]), on=KEY, how="inner")
    if merged is None:
        raise RuntimeError("No prediction files were provided.")
    score_cols = [f"score_{name}" for name in names]
    scores = merged[score_cols].apply(pd.to_numeric, errors="coerce")
    mask = np.isfinite(scores.to_numpy(dtype=np.float64)).all(axis=1)
    dropped = int((~mask).sum())
    if dropped:
        print(f"[WARN] dropping rows with non-finite scores: dropped={dropped} kept={int(mask.sum())}")
    merged = merged.loc[mask].copy()
    merged[score_cols] = scores.loc[mask].astype(np.float32)
    return names, merged


def weight_grid(n, step):
    units = int(round(1.0 / step))
    for parts in product(range(units + 1), repeat=n):
        if sum(parts) == units:
            yield [p / units for p in parts]


def weighted_score(df, names, weights):
    score = np.zeros(len(df), dtype=np.float64)
    for name, weight in zip(names, weights):
        score += float(weight) * df[f"score_{name}"].to_numpy(dtype=np.float64)
    return score


def metrics(y, score, threshold=0.35):
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    pred = (score > float(threshold)).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "Rec": recall_score(y, pred, zero_division=0),
        "SPE": tn / (tn + fp) if (tn + fp) else float("nan"),
        "Acc": accuracy_score(y, pred),
        "Pre": precision_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "MCC": matthews_corrcoef(y, pred),
        "AUC": safe_auc(y, score),
        "AUPR": safe_ap(y, score),
    }


def sweep(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names, df = merge_preds(args.pred)
    y = df["label"].to_numpy()
    rows = []
    for weights in weight_grid(len(names), args.step):
        score = weighted_score(df, names, weights)
        row = {f"w_{name}": float(w) for name, w in zip(names, weights)}
        row.update({"aupr": safe_ap(y, score), "auc": safe_auc(y, score)})
        rows.append(row)
    result = pd.DataFrame(rows).sort_values("aupr", ascending=False)
    result.to_csv(out / "global_weight_sweep.csv", index=False)
    print(result.head(10).to_string(index=False))


def eval_best(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    best = pd.read_csv(args.sweep).sort_values("aupr", ascending=False).iloc[0]
    names, df = merge_preds(args.pred)
    weights = [float(best[f"w_{name}"]) for name in names]
    df["score_ensemble"] = weighted_score(df, names, weights)
    rows = ensemble_metric_rows(df, names, weights, valid_best_aupr=float(best["aupr"]))
    pd.DataFrame([best]).to_csv(out / "selected_validation_weight.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "ensemble_metrics.csv", index=False)
    df.to_csv(out / "ensemble_residue_predictions.csv.gz", index=False, compression="gzip")
    print(pd.DataFrame(rows).to_string(index=False))


def ensemble_metric_rows(df, names, weights, valid_best_aupr=float("nan")):
    y = df["label"].to_numpy()
    weight_cols = {f"w_{name}": float(w) for name, w in zip(names, weights)}
    rows = [{
        "group": "global",
        "ligand": "ALL",
        "n_res": int(len(df)),
        "n_pos": int(y.sum()),
        "aupr": safe_ap(y, df["score_ensemble"]),
        "auc": safe_auc(y, df["score_ensemble"]),
        "valid_best_aupr": valid_best_aupr,
        **weight_cols,
    }]
    for ligand, group in df.groupby("ligand"):
        yy = group["label"].to_numpy()
        rows.append({
            "group": "ligand",
            "ligand": ligand,
            "n_res": int(len(group)),
            "n_pos": int(yy.sum()),
            "aupr": safe_ap(yy, group["score_ensemble"]),
            "auc": safe_auc(yy, group["score_ensemble"]),
            "valid_best_aupr": valid_best_aupr,
            **weight_cols,
        })
    return rows


def to_test_csv(args):
    df = pd.read_csv(
        args.pred,
        compression="gzip" if args.pred.endswith(".gz") else None,
        keep_default_na=False,
    )
    df["ligand"] = df["ligand"].astype(str)
    score_col = args.score_col or ("score_ensemble" if "score_ensemble" in df.columns else "score_full")
    rows = []
    for ligand in LIGAND_ORDER + [x for x in sorted(df["ligand"].unique()) if x not in LIGAND_ORDER]:
        group = df[df["ligand"] == ligand]
        if group.empty:
            continue
        row = metrics(group["label"], group[score_col], args.threshold)
        row["ligand"] = ligand
        rows.append(row)
    row = metrics(df["label"], df[score_col], args.threshold)
    row["ligand"] = "test"
    rows.append(row)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows, columns=["ligand", "Rec", "SPE", "Acc", "Pre", "F1", "MCC", "AUC", "AUPR"])
    table.to_csv(out, index=False)
    print(table.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="PLB-SiteFusion ensemble utilities.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("sweep", help="sweep validation global weights")
    p.add_argument("--pred", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--step", type=float, default=0.05)
    p.set_defaults(func=sweep)

    p = sub.add_parser("eval-best", help="evaluate test using best validation weights")
    p.add_argument("--pred", nargs="+", required=True)
    p.add_argument("--sweep", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=eval_best)

    p = sub.add_parser("to-test-csv", help="convert residue predictions to the per-ligand test.csv format")
    p.add_argument("--pred", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--score_col", default="")
    p.add_argument("--threshold", type=float, default=0.35)
    p.set_defaults(func=to_test_csv)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
