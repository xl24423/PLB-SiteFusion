from __future__ import annotations

import argparse
import gzip
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


KEY_COLS = ["protein", "ligand", "res_idx1"]
GROUP_COLS = ["protein", "ligand"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare residue-level errors from multiple PLB-SiteFusion prediction outputs. "
            "Inputs should be residue_predictions.csv.gz files produced by diagnose_model_behavior.py."
        )
    )
    parser.add_argument(
        "--pred",
        nargs="+",
        required=True,
        help="Model prediction specs: name=/path/to/residue_predictions.csv.gz",
    )
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--score_col", default="score_full")
    parser.add_argument("--min_models", type=int, default=2)
    parser.add_argument("--topk_mode", default="npos", choices=["npos", "10"])
    return parser.parse_args()


def parse_pred_specs(specs: Sequence[str]) -> List[Tuple[str, str]]:
    out = []
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"Prediction spec must be name=path, got: {spec}")
        name, path = spec.split("=", 1)
        name = name.strip()
        path = path.strip()
        if not name:
            raise ValueError(f"Empty model name in spec: {spec}")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        out.append((name, path))
    names = [x[0] for x in out]
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate model names: {names}")
    return out


def safe_ap(y_true, score) -> float:
    y = np.asarray(y_true, dtype=np.float32)
    s = np.asarray(score, dtype=np.float32)
    mask = np.isfinite(s) & np.isfinite(y)
    y = y[mask]
    s = s[mask]
    if y.size == 0 or y.sum() <= 0:
        return float("nan")
    return float(average_precision_score(y, s))


def safe_auc(y_true, score) -> float:
    y = np.asarray(y_true, dtype=np.float32)
    s = np.asarray(score, dtype=np.float32)
    mask = np.isfinite(s) & np.isfinite(y)
    y = y[mask]
    s = s[mask]
    if y.size == 0 or len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def load_prediction(name: str, path: str, score_col: str) -> pd.DataFrame:
    usecols = KEY_COLS + ["label", "n_pos", "n_res", score_col]
    compression = "gzip" if path.endswith(".gz") else None
    df = pd.read_csv(path, usecols=usecols, compression=compression, keep_default_na=False)
    df = df.rename(columns={score_col: f"score_{name}"})
    df["label"] = df["label"].astype(np.int8)
    df["res_idx1"] = df["res_idx1"].astype(np.int32)
    df["n_pos"] = df["n_pos"].astype(np.int32)
    df["n_res"] = df["n_res"].astype(np.int32)
    return df


def merge_predictions(specs: Sequence[Tuple[str, str]], score_col: str) -> pd.DataFrame:
    merged = None
    for idx, (name, path) in enumerate(specs):
        df = load_prediction(name, path, score_col)
        if merged is None:
            merged = df
        else:
            before = len(merged)
            df = df.drop(columns=["label", "n_pos", "n_res"])
            merged = merged.merge(df, on=KEY_COLS, how="inner")
            if len(merged) != before:
                print(f"[WARN] inner merge changed row count: before={before} after={len(merged)} model={name}", flush=True)
    if merged is None:
        raise RuntimeError("No predictions loaded.")
    return merged


def drop_nonfinite_scores(df: pd.DataFrame, model_names: Sequence[str]) -> pd.DataFrame:
    score_cols = [f"score_{name}" for name in model_names]
    scores = df[score_cols].apply(pd.to_numeric, errors="coerce")
    key_mask = df[KEY_COLS].notna().all(axis=1)
    npos = pd.to_numeric(df["n_pos"], errors="coerce")
    nres = pd.to_numeric(df["n_res"], errors="coerce")
    meta_mask = np.isfinite(npos.to_numpy(dtype=np.float64)) & np.isfinite(nres.to_numpy(dtype=np.float64))
    score_mask = np.isfinite(scores.to_numpy(dtype=np.float64)).all(axis=1)
    mask = key_mask & meta_mask & score_mask
    dropped = int((~mask).sum())
    if dropped:
        bad = df.loc[~mask, KEY_COLS + score_cols].head(20)
        print(f"[WARN] dropping rows with non-finite scores: dropped={dropped} kept={int(mask.sum())}", flush=True)
        print(bad.to_string(index=False), flush=True)
    out = df.loc[mask].copy()
    out[score_cols] = scores.loc[mask].astype(np.float32)
    out["n_pos"] = npos.loc[mask].astype(np.int32)
    out["n_res"] = nres.loc[mask].astype(np.int32)
    return out


def add_rank_columns(df: pd.DataFrame, model_names: Sequence[str], topk_mode: str) -> pd.DataFrame:
    out = df.copy()
    for name in model_names:
        score_col = f"score_{name}"
        rank_col = f"rank_{name}"
        top_col = f"top_{name}"
        rank = out.groupby(GROUP_COLS, dropna=False)[score_col].rank(method="first", ascending=False)
        bad_rank = rank.isna()
        if bad_rank.any():
            print(
                f"[WARN] dropping rows with invalid rank for {name}: dropped={int(bad_rank.sum())}",
                flush=True,
            )
            out = out.loc[~bad_rank].copy()
            rank = rank.loc[~bad_rank]
        out[rank_col] = rank.astype(np.int32)
        if topk_mode == "10":
            k = 10
            out[top_col] = out[rank_col] <= k
        else:
            out[top_col] = out[rank_col] <= out["n_pos"].clip(lower=1)
    return out


def overall_metrics(df: pd.DataFrame, model_names: Sequence[str]) -> pd.DataFrame:
    rows = []
    y = df["label"].to_numpy(dtype=np.float32)
    for name in model_names:
        score = df[f"score_{name}"].to_numpy(dtype=np.float32)
        rows.append(
            {
                "model": name,
                "n_res": int(len(df)),
                "n_pos": int(df["label"].sum()),
                "aupr": safe_ap(y, score),
                "auc": safe_auc(y, score),
            }
        )
    score_cols = [f"score_{name}" for name in model_names]
    mean_score = df[score_cols].mean(axis=1)
    max_score = df[score_cols].max(axis=1)
    oracle_score = []
    for _, row in df.iterrows():
        scores = [row[col] for col in score_cols]
        oracle_score.append(max(scores) if row["label"] == 1 else min(scores))
    rows.extend(
        [
            {
                "model": "mean_ensemble",
                "n_res": int(len(df)),
                "n_pos": int(df["label"].sum()),
                "aupr": safe_ap(y, mean_score),
                "auc": safe_auc(y, mean_score),
            },
            {
                "model": "max_score_ensemble",
                "n_res": int(len(df)),
                "n_pos": int(df["label"].sum()),
                "aupr": safe_ap(y, max_score),
                "auc": safe_auc(y, max_score),
            },
            {
                "model": "oracle_score_envelope",
                "n_res": int(len(df)),
                "n_pos": int(df["label"].sum()),
                "aupr": safe_ap(y, oracle_score),
                "auc": safe_auc(y, oracle_score),
            },
        ]
    )
    return pd.DataFrame(rows)


def per_sample_metrics(df: pd.DataFrame, model_names: Sequence[str]) -> pd.DataFrame:
    rows = []
    for (protein, ligand), g in df.groupby(GROUP_COLS, sort=False):
        y = g["label"].to_numpy(dtype=np.float32)
        row = {
            "protein": protein,
            "ligand": ligand,
            "n_res": int(g["n_res"].iloc[0]),
            "n_pos": int(g["n_pos"].iloc[0]),
        }
        aps = []
        for name in model_names:
            ap = safe_ap(y, g[f"score_{name}"])
            row[f"ap_{name}"] = ap
            aps.append(ap)
        score_cols = [f"score_{name}" for name in model_names]
        row["ap_mean_ensemble"] = safe_ap(y, g[score_cols].mean(axis=1))
        row["best_single_ap"] = float(np.nanmax(aps)) if aps else float("nan")
        row["worst_single_ap"] = float(np.nanmin(aps)) if aps else float("nan")
        row["ap_spread"] = row["best_single_ap"] - row["worst_single_ap"]
        row["all_bad_ap_lt_0_2"] = bool(all((not np.isfinite(ap)) or ap < 0.2 for ap in aps))
        row["any_good_ap_gt_0_8"] = bool(any(np.isfinite(ap) and ap > 0.8 for ap in aps))
        rows.append(row)
    return pd.DataFrame(rows)


def ap_correlation(sample_df: pd.DataFrame, model_names: Sequence[str]) -> pd.DataFrame:
    cols = [f"ap_{name}" for name in model_names]
    return sample_df[cols].corr(method="spearman")


def top_error_sets(df: pd.DataFrame, model_names: Sequence[str]) -> Dict[str, Dict[str, set]]:
    sets: Dict[str, Dict[str, set]] = {}
    for name in model_names:
        top = df[f"top_{name}"]
        false_pos = df[(df["label"] == 0) & top]
        missed_pos = df[(df["label"] == 1) & (~top)]
        sets[name] = {
            "false_positive_top": set(map(tuple, false_pos[KEY_COLS].to_numpy())),
            "missed_positive": set(map(tuple, missed_pos[KEY_COLS].to_numpy())),
        }
    return sets


def pairwise_overlap(error_sets: Dict[str, Dict[str, set]], model_names: Sequence[str]) -> pd.DataFrame:
    rows = []
    for err_type in ["false_positive_top", "missed_positive"]:
        for i, a in enumerate(model_names):
            for b in model_names[i + 1 :]:
                sa = error_sets[a][err_type]
                sb = error_sets[b][err_type]
                inter = len(sa & sb)
                union = len(sa | sb)
                rows.append(
                    {
                        "error_type": err_type,
                        "model_a": a,
                        "model_b": b,
                        "n_a": len(sa),
                        "n_b": len(sb),
                        "intersection": inter,
                        "union": union,
                        "jaccard": inter / union if union else float("nan"),
                        "overlap_a": inter / len(sa) if sa else float("nan"),
                        "overlap_b": inter / len(sb) if sb else float("nan"),
                    }
                )
    return pd.DataFrame(rows)


def consensus_error_table(df: pd.DataFrame, model_names: Sequence[str]) -> pd.DataFrame:
    out = df[KEY_COLS + ["label", "n_pos", "n_res"]].copy()
    top_cols = [f"top_{name}" for name in model_names]
    out["n_models_top"] = df[top_cols].sum(axis=1).astype(np.int16)
    out["missed_by_models"] = ((out["label"] == 1) & (out["n_models_top"] == 0)).astype(np.int8)
    out["false_top_by_models"] = np.where(out["label"] == 0, out["n_models_top"], 0).astype(np.int16)
    score_cols = [f"score_{name}" for name in model_names]
    out["score_mean"] = df[score_cols].mean(axis=1)
    out["score_std"] = df[score_cols].std(axis=1)
    return out


def ligand_summary(sample_df: pd.DataFrame, df: pd.DataFrame, model_names: Sequence[str]) -> pd.DataFrame:
    rows = []
    for ligand, g in df.groupby("ligand", sort=False):
        y = g["label"].to_numpy(dtype=np.float32)
        row = {
            "ligand": ligand,
            "n_res": int(len(g)),
            "n_pos": int(g["label"].sum()),
        }
        for name in model_names:
            row[f"aupr_{name}"] = safe_ap(y, g[f"score_{name}"])
        row["aupr_mean_ensemble"] = safe_ap(y, g[[f"score_{name}" for name in model_names]].mean(axis=1))
        sg = sample_df[sample_df["ligand"] == ligand]
        row["samples"] = int(len(sg))
        row["all_bad_samples"] = int(sg["all_bad_ap_lt_0_2"].sum())
        row["complementary_samples"] = int(((sg["ap_spread"] > 0.2) & sg["any_good_ap_gt_0_8"]).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def write_summary(
    out_dir: Path,
    metrics: pd.DataFrame,
    overlap: pd.DataFrame,
    sample_df: pd.DataFrame,
    ligand_df: pd.DataFrame,
    model_names: Sequence[str],
) -> None:
    lines = ["# Model Error Complementarity", ""]
    lines.append("## Overall")
    lines.append("")
    lines.append("| model | AUPR | AUC |")
    lines.append("|---|---:|---:|")
    for row in metrics.itertuples(index=False):
        lines.append(f"| {row.model} | {row.aupr:.6f} | {row.auc:.6f} |")

    lines.extend(["", "## Error Overlap", ""])
    if not overlap.empty:
        for err_type, g in overlap.groupby("error_type"):
            lines.append(f"- {err_type}: mean Jaccard={g['jaccard'].mean():.4f}, max={g['jaccard'].max():.4f}")

    lines.extend(["", "## Sample Complementarity", ""])
    lines.append(f"- total samples: {len(sample_df)}")
    lines.append(f"- all models AP<0.2: {int(sample_df['all_bad_ap_lt_0_2'].sum())}")
    lines.append(f"- high complementarity samples (spread>0.2 and any AP>0.8): {int(((sample_df['ap_spread'] > 0.2) & sample_df['any_good_ap_gt_0_8']).sum())}")

    lines.extend(["", "## Ligands", ""])
    show_cols = ["ligand", "samples", "all_bad_samples", "complementary_samples"] + [f"aupr_{name}" for name in model_names] + ["aupr_mean_ensemble"]
    for row in ligand_df[show_cols].itertuples(index=False):
        values = row._asdict()
        model_bits = ", ".join(f"{name}={values[f'aupr_{name}']:.4f}" for name in model_names)
        lines.append(
            f"- {values['ligand']}: samples={values['samples']}, all_bad={values['all_bad_samples']}, "
            f"complementary={values['complementary_samples']}, {model_bits}, mean_ens={values['aupr_mean_ensemble']:.4f}"
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- If pairwise error Jaccard is high and oracle_score_envelope is only slightly above the best model, the models share the same input/label bottleneck.",
            "- If mean_ensemble beats every single model, errors are usefully complementary and simple ensembling is worth trying.",
            "- If many samples have large AP spread, inspect those samples to learn which model behavior rescues them.",
        ]
    )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    specs = parse_pred_specs(args.pred)
    if len(specs) < args.min_models:
        raise ValueError(f"Need at least {args.min_models} models, got {len(specs)}")
    model_names = [name for name, _path in specs]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[LOAD] models={model_names}", flush=True)
    df = merge_predictions(specs, args.score_col)
    df = drop_nonfinite_scores(df, model_names)
    df = add_rank_columns(df, model_names, args.topk_mode)
    print(f"[MERGED] rows={len(df)} complexes={df[GROUP_COLS].drop_duplicates().shape[0]}", flush=True)

    metrics = overall_metrics(df, model_names)
    metrics.to_csv(out_dir / "overall_metrics.csv", index=False)

    sample_df = per_sample_metrics(df, model_names)
    sample_df.to_csv(out_dir / "sample_complementarity.csv", index=False)

    corr = ap_correlation(sample_df, model_names)
    corr.to_csv(out_dir / "sample_ap_spearman.csv")

    error_sets = top_error_sets(df, model_names)
    overlap = pairwise_overlap(error_sets, model_names)
    overlap.to_csv(out_dir / "pairwise_error_overlap.csv", index=False)

    consensus = consensus_error_table(df, model_names)
    consensus.to_csv(out_dir / "consensus_residue_errors.csv.gz", index=False, compression="gzip")

    ligand_df = ligand_summary(sample_df, df, model_names)
    ligand_df.to_csv(out_dir / "ligand_complementarity.csv", index=False)

    write_summary(out_dir, metrics, overlap, sample_df, ligand_df, model_names)
    print(f"[DONE] wrote {out_dir}", flush=True)


if __name__ == "__main__":
    main()
