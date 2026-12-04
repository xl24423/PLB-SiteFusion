from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from Bio import SeqIO


VARIANT_NAMES = [
    "fullpose",
    "fullpose_iondrop010",
    "posechem",
    "posechem_iondrop010",
]

OUTPUT_SUFFIX = {
    "fullpose": "ens_fullpose_pat5",
    "fullpose_iondrop010": "ens_fullpose_iondrop010_pat5",
    "posechem": "ens_posechem_pat5",
    "posechem_iondrop010": "ens_posechem_iondrop010_pat5",
}


def run(cmd, env=None):
    print(" ".join(map(str, cmd)), flush=True)
    subprocess_env = os.environ.copy()
    if env:
        subprocess_env.update(env)
    import subprocess

    subprocess.run(cmd, check=True, env=subprocess_env)


def copy_or_link(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    if src.is_dir():
        try:
            os.symlink(src, dst, target_is_directory=True)
        except OSError:
            shutil.copytree(src, dst)
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def ensure_protein_lm_features(fasta_path: Path, source_dir: Path, out_dir: Path, model_dir: Path, device: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    records = list(SeqIO.parse(str(fasta_path), "fasta"))
    missing = [record for record in records if not (out_dir / f"{record.id}.npy").exists()]
    if not missing:
        return

    need_generate = []
    for record in missing:
        src = source_dir / f"{record.id}.npy"
        dst = out_dir / f"{record.id}.npy"
        if src.exists():
            shutil.copy2(src, dst)
        else:
            need_generate.append(record)
    if not need_generate:
        return

    if not model_dir.exists():
        names = ", ".join(record.id for record in need_generate[:5])
        raise FileNotFoundError(f"Missing Ankh features for {names}, and Ankh model not found: {model_dir}")

    from transformers import AutoTokenizer, T5EncoderModel

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = T5EncoderModel.from_pretrained(str(model_dir)).to(device).eval()
    for record in need_generate:
        seq = str(record.seq)
        ids = tokenizer.batch_encode_plus(
            [list(seq)],
            add_special_tokens=True,
            padding=True,
            is_split_into_words=True,
            return_tensors="pt",
        )
        ids = {k: v.to(device) for k, v in ids.items()}
        with torch.no_grad():
            emb = model(**ids).last_hidden_state[0, : len(seq)].detach().cpu().numpy().astype(np.float32)
        np.save(out_dir / f"{record.id}.npy", emb)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def prepare_once(args) -> Path:
    os.environ["PLB_SITEFUSION_EXPERIMENT"] = "fullpose"
    reset_modules()
    from .config import nn_config, pretrain_path
    from .prediction import getDSSP, getEmbed, getESMFold, getMSMS, getMolEmbed
    from .utils import readDataList

    out = Path(args.outpath).resolve()
    raw = out / "_single_model_input"
    protein_lm_name = nn_config.get("protein_lm_name", "ankh")
    raw.mkdir(parents=True, exist_ok=True)
    for sub in ["pdb", "dssp", "pos", protein_lm_name]:
        (raw / sub).mkdir(parents=True, exist_ok=True)

    tools = Path(os.environ.get("PLB_SITEFUSION_TOOLS_DIR", Path(__file__).resolve().parents[1] / "tools"))
    pretrain_path["esmfold_path"] = str(tools / "esmfold_v1")
    pretrain_path["ankh_path"] = str(tools / "ankh-large")
    pretrain_path["molformer_path"] = str(tools / "MoLFormer-XL-both-10pct")
    device = f"cuda:{args.gpu_id[0]}" if torch.cuda.is_available() else "cpu"

    if args.input_pdbpath:
        input_pdb = Path(args.input_pdbpath)
        if not input_pdb.exists():
            raise FileNotFoundError(input_pdb)
        for prot, _lig in readDataList(args.input_fasta):
            src = input_pdb / f"{prot}.pdb"
            if src.exists():
                shutil.copy2(src, raw / "pdb" / src.name)

    missing_pdb = []
    for prot, _lig in readDataList(args.input_fasta):
        if not (raw / "pdb" / f"{prot}.pdb").exists():
            missing_pdb.append(prot)
    if missing_pdb:
        if args.no_download and not Path(pretrain_path["esmfold_path"]).exists():
            raise FileNotFoundError(
                f"Missing PDB for {missing_pdb[:5]} and ESMFold weights not found: "
                f"{pretrain_path['esmfold_path']}. Provide -ip with all PDBs or install weights."
            )
        getESMFold(args.input_fasta, fold_path=pretrain_path["esmfold_path"], out_path=str(raw / "pdb") + "/", device=device)
    else:
        print("All input PDB files are available; skip ESMFold.")
    getDSSP(str(raw / "pdb") + "/", dssp_path=str(tools / "mkdssp"))
    getMSMS(str(raw / "pdb") + "/", msms_path=str(tools / "msms"))

    target_fasta = raw / "protein.fa"
    if Path(args.input_fasta).resolve() != target_fasta.resolve():
        shutil.copy2(args.input_fasta, target_fasta)
    if not Path(pretrain_path["molformer_path"]).exists():
        raise FileNotFoundError(f"Missing MolFormer weights: {pretrain_path['molformer_path']}")
    ensure_protein_lm_features(
        fasta_path=target_fasta,
        source_dir=Path(pretrain_path["protein_lm_dir"]),
        out_dir=raw / protein_lm_name,
        model_dir=Path(pretrain_path["ankh_path"]),
        device=device,
    )
    getMolEmbed(
        str(target_fasta),
        smiles_file=args.input_ligand or None,
        mol_path=pretrain_path["molformer_path"],
        device=device,
    )
    if args.pose_root:
        copy_or_link(Path(args.pose_root).resolve(), raw / "pose")
    if args.conservation_dir:
        copy_or_link(Path(args.conservation_dir).resolve(), raw / "conservation_reweight")
    return raw


def reset_modules():
    package = __package__ or "plb_sitefusion"
    for module in [
        f"{package}.config",
        f"{package}.model",
        f"{package}.readData",
        f"{package}.train",
        f"{package}.prediction",
    ]:
        if module in sys.modules:
            del sys.modules[module]


def load_model_builders(experiment: str):
    os.environ["PLB_SITEFUSION_EXPERIMENT"] = experiment
    reset_modules()
    from .train import build_model, forward_with_extra

    return build_model, forward_with_extra


def load_fold_models(model_dir: Path, experiment: str, device: torch.device, device_ids):
    build_model, forward_with_extra = load_model_builders(experiment)
    models = []
    ckpts = sorted(model_dir.glob("fold*.ckpt"))
    if not ckpts:
        raise FileNotFoundError(f"No fold*.ckpt found in {model_dir}")
    print(f"Loading {len(ckpts)} checkpoint(s) from {model_dir}")
    for ckpt in ckpts:
        state = torch.load(ckpt, map_location=device)
        if any(k.startswith("module.") for k in state):
            state = {k.replace("module.", "", 1): v for k, v in state.items()}
        model = build_model().to(device)
        model.load_state_dict(state, strict=False)
        if len(device_ids) > 1:
            model = torch.nn.DataParallel(model, device_ids=device_ids)
        model.eval()
        models.append(model)
    return models, forward_with_extra


def predict_one(raw_dir: Path, model_dir: Path, experiment: str, args) -> pd.DataFrame:
    os.environ["PLB_SITEFUSION_EXPERIMENT"] = experiment
    reset_modules()
    from Bio import SeqIO
    from torch.utils.data import DataLoader
    from .utils import readDataList
    from .prediction import getReprDict
    from .readData import LoadData

    device = torch.device(f"cuda:{args.gpu_id[0]}" if torch.cuda.is_available() else "cpu")
    models, forward_with_extra = load_fold_models(model_dir, experiment, device, args.gpu_id)

    ligand_dict, repr_dict = getReprDict(str(raw_dir), repr_path=str(Path(os.environ.get("PLB_SITEFUSION_TOOLS_DIR", Path(__file__).resolve().parents[1] / "tools")) / "repr.pkl"))
    fasta_path = raw_dir / "protein.fa"
    fa_dict = SeqIO.to_dict(SeqIO.parse(str(fasta_path), "fasta"))
    seq_dict = {record.id: str(record.seq) for record in fa_dict.values()}

    test_list = readDataList(str(fasta_path))
    data = LoadData(
        name_list=test_list,
        proj_dir=str(raw_dir),
        lig_dict=ligand_dict,
        repr_dict=repr_dict,
        seq_dict=seq_dict,
        pose_geom_dir=str(raw_dir / "pose"),
        conservation_dir=str(raw_dir / "conservation_reweight"),
    )
    loader = DataLoader(data, batch_size=args.batch, collate_fn=data.collate_fn, shuffle=False, drop_last=False)

    rows = []
    with torch.no_grad():
        for batch in loader:
            names, ligs = batch[0], batch[1]
            tensors = [x.to(device) for x in batch[2:]]
            if len(tensors) == 4:
                rfeat, ligand, xyz, mask = tensors
                pose_geom_feat = None
                conservation_feat = None
            elif len(tensors) == 5:
                rfeat, ligand, xyz, extra, mask = tensors
                if int(extra.shape[-1]) == 80:
                    pose_geom_feat = extra
                    conservation_feat = None
                else:
                    pose_geom_feat = None
                    conservation_feat = extra
            elif len(tensors) == 6:
                rfeat, ligand, xyz, pose_geom_feat, conservation_feat, mask = tensors
            else:
                raise ValueError(f"Unexpected prediction batch length: {len(batch)}")
            probs = []
            for model in models:
                pred = forward_with_extra(
                    model,
                    rfeat,
                    ligand,
                    xyz,
                    mask,
                    pose_geom_feat=pose_geom_feat,
                    conservation_feat=conservation_feat,
                ).sigmoid()
                probs.append(pred)
            prob = torch.stack(probs, dim=0).mean(dim=0).detach().cpu().numpy()
            mask_np = mask.detach().cpu().numpy()
            for i, name in enumerate(names):
                n = int(mask_np[i].sum())
                rows.append(
                    {
                        "Protein Name": name,
                        "Ligand Name": ligs[i],
                        f"score_{experiment}": prob[i, :n].astype(float).tolist(),
                    }
                )
    return pd.DataFrame(rows)


def load_validation_selected_weights(path: str, names: list[str]) -> dict[str, float]:
    table = pd.read_csv(path)
    if "aupr" in table.columns and len(table) > 1:
        row = table.sort_values("aupr", ascending=False).iloc[0]
    else:
        row = table.iloc[0]
    weights = {name: float(row[f"w_{name}"]) for name in names}
    total = sum(weights.values())
    if total <= 0:
        raise ValueError(f"Fusion weights in {path} sum to {total}.")
    return {name: value / total for name, value in weights.items()}


def fusion_weights(weight_csv: str):
    return load_validation_selected_weights(weight_csv, VARIANT_NAMES)


def merge_predictions(raw_dir: Path, pred_tables: dict[str, pd.DataFrame], out_dir: Path, weight_csv: str) -> None:
    with open(raw_dir / "smiles.txt", errors="ignore") as f:
        smiles = {line.split()[0]: line.split()[1] for line in f if len(line.split()) >= 2}
    from Bio import SeqIO

    seq = {r.id: str(r.seq) for r in SeqIO.parse(str(raw_dir / "protein.fa"), "fasta")}
    base = None
    for name, table in pred_tables.items():
        cols = ["Protein Name", "Ligand Name", f"score_{name}"]
        base = table[cols] if base is None else base.merge(table[cols], on=["Protein Name", "Ligand Name"])

    ensemble_scores = []
    weights = fusion_weights(weight_csv)
    for _, row in base.iterrows():
        score = None
        for name, weight in weights.items():
            arr = np.asarray(row[f"score_{name}"], dtype=np.float64)
            score = arr * weight if score is None else score + arr * weight
        ensemble_scores.append(score.astype(float).tolist())

    result = pd.DataFrame(
        {
            "Protein Name": base["Protein Name"],
            "Protein Sequence": [seq[x] for x in base["Protein Name"]],
            "Ligand Name": base["Ligand Name"],
            "Ligand SMILES": [smiles.get(x, "") for x in base["Ligand Name"]],
            "Binding Site Probability": ensemble_scores,
        }
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_dir / "RESULT.csv", index=False)


def maybe_cluster(out_dir: Path):
    from .prediction import cluster_residues

    cluster_residues(str(out_dir))


def main():
    parser = argparse.ArgumentParser(description="Four-model PLB-SiteFusion ensemble prediction.")
    parser.add_argument("-if", "--input_fasta", required=True)
    parser.add_argument("-ip", "--input_pdbpath", default="")
    parser.add_argument("-il", "--input_ligand", default="")
    parser.add_argument("-op", "--outpath", default="./ensemble_prediction_output")
    parser.add_argument("-b", "--batch", type=int, default=1)
    parser.add_argument("-g", "--gpu_id", default=[0], nargs="+", type=int)
    parser.add_argument("--root", default=os.environ.get("PLB_SITEFUSION_ROOT", "data"))
    parser.add_argument("--dataset", default=os.environ.get("PLB_SITEFUSION_DATASET", "GPSite"))
    parser.add_argument("--pose_root", default="")
    parser.add_argument("--conservation_dir", default="")
    parser.add_argument("--fusion_weight_csv", required=True, help="CSV generated by validation-set weight selection.")
    parser.add_argument("--no_download", action="store_true", default=True)
    parser.add_argument("--cluster", action="store_true")
    parser.add_argument("--keep_single_outputs", action="store_true")
    args = parser.parse_args()

    os.environ["PLB_SITEFUSION_ROOT"] = args.root
    os.environ["PLB_SITEFUSION_DATASET"] = args.dataset
    out_dir = Path(args.outpath).resolve()
    raw_dir = prepare_once(args)

    pred_tables = {}
    for experiment in VARIANT_NAMES:
        model_dir = Path(args.root) / "Output" / f"{args.dataset}_{OUTPUT_SUFFIX[experiment]}"
        pred_tables[experiment] = predict_one(raw_dir, model_dir, experiment, args)

    merge_predictions(raw_dir, pred_tables, out_dir, args.fusion_weight_csv)
    if args.cluster:
        copy_or_link(raw_dir / "pdb", out_dir / "pdb")
        maybe_cluster(out_dir)
    if not args.keep_single_outputs:
        shutil.rmtree(raw_dir, ignore_errors=True)
    print("saved", out_dir / "RESULT.csv")


if __name__ == "__main__":
    main()
