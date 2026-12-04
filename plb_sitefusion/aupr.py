import argparse
from pathlib import Path

import pandas as pd


def find_col(df, candidates):
    lower_map = {c.lower(): c for c in df.columns}
    for x in candidates:
        if x.lower() in lower_map:
            return lower_map[x.lower()]
    return None


def read_one_csv(path: Path):
    df = pd.read_csv(path)

    ligand_col = find_col(df, ["ligand", "lig", "ligand_name"])
    aupr_col = find_col(df, ["AUPR", "aupr", "aupr_value"])

    if ligand_col is None:
        raise ValueError(f"{path} 中找不到 ligand 列，当前列名: {list(df.columns)}")

    if aupr_col is None:
        raise ValueError(f"{path} 中找不到 AUPR 列，当前列名: {list(df.columns)}")

    out = df[[ligand_col, aupr_col]].copy()
    out.columns = ["ligand", "AUPR"]
    out["source_file"] = str(path)

    return out


def collect_csvs(input_path: Path):
    if input_path.is_file():
        return [input_path]

    if input_path.is_dir():
        return sorted(input_path.rglob("*.csv"))

    raise FileNotFoundError(f"路径不存在: {input_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        required=True,
        help="csv 文件路径，或者包含多个 csv 的目录",
    )
    parser.add_argument(
        "--out",
        default="ligand_aupr_summary.csv",
        help="输出统计结果 csv",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    csv_files = collect_csvs(input_path)

    if len(csv_files) == 0:
        raise RuntimeError(f"没有找到 csv 文件: {input_path}")

    all_dfs = []
    for p in csv_files:
        try:
            all_dfs.append(read_one_csv(p))
            print(f"[OK] {p}")
        except Exception as e:
            print(f"[SKIP] {p} reason={e}")

    if len(all_dfs) == 0:
        raise RuntimeError("没有成功读取任何 csv")

    df = pd.concat(all_dfs, ignore_index=True)

    # 清理 ligand 和 AUPR
    df["ligand"] = df["ligand"].astype(str).str.strip()
    df["AUPR"] = pd.to_numeric(df["AUPR"], errors="coerce")

    # 跳过 ligand 名为 test 的行
    df = df[df["ligand"].str.lower() != "test"]

    # 去掉无效 AUPR
    df = df.dropna(subset=["AUPR"])

    if len(df) == 0:
        raise RuntimeError("过滤后没有有效 AUPR 数据")

    # 如果同一个 ligand 有多行，先对该 ligand 求平均
    ligand_summary = (
        df.groupby("ligand", as_index=False)
        .agg(
            AUPR=("AUPR", "mean"),
            n_rows=("AUPR", "size"),
        )
        .sort_values("AUPR", ascending=False)
    )

    ligand_macro_aupr = ligand_summary["AUPR"].mean()

    print("=" * 80)
    print(f"csv_files: {len(csv_files)}")
    print(f"valid_rows: {len(df)}")
    print(f"n_ligands: {len(ligand_summary)}")
    print(f"ligand_macro_aupr: {ligand_macro_aupr:.6f}")
    print("=" * 80)

    print(ligand_summary.to_string(index=False))

    out_path = Path(args.out)
    ligand_summary.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()