"""Training script for a single PLB-SiteFusion model variant."""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path

import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import dataset, nn_config, root_path
from .dataset import BindingDataset, read_data_list
from .model import PLBSiteFusion, get_std_opt, set_all_seed

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
OUTPUT_NAME = nn_config.get("output_name", dataset)


def unpack_batch(batch):
    if batch is None:
        return None
    batch = list(batch)
    rfeat, ligand, xyz = batch[:3]
    mask, y_true = batch[-2:]
    pose_feat, cons_feat = None, None
    pose_dim = int(nn_config.get("pose_geom_dim", 80))
    cons_dim = int(nn_config.get("conservation_dim", 8))
    for item in batch[3:-2]:
        w = int(item.shape[-1])
        if w == pose_dim and pose_feat is None:
            pose_feat = item
        elif w == cons_dim and cons_feat is None:
            cons_feat = item
        else:
            raise ValueError(f"Unexpected optional feature shape: {tuple(item.shape)}")
    return rfeat, ligand, xyz, pose_feat, cons_feat, mask, y_true


def move_batch_to_device(batch, device):
    return [x.to(device) if torch.is_tensor(x) else x for x in batch]


def build_model(device=None) -> PLBSiteFusion:
    target = DEVICE if device is None else device
    return PLBSiteFusion(
        rfeat_dim=nn_config["rfeat_dim"],
        ligand_dim=nn_config["ligand_dim"],
        hidden_dim=nn_config["hidden_dim"],
        heads=nn_config["heads"],
        augment_eps=nn_config["augment_eps"],
        rbf_num=nn_config["rbf_num"],
        top_k=nn_config["top_k"],
        attn_drop=nn_config["attn_drop"],
        dropout=nn_config["dropout"],
        num_layers=nn_config["num_layers"],
        pose_dim=nn_config["pose_geom_dim"],
        rfeat_hidden_dim=nn_config.get("rfeat_hidden_dim"),
        rfeat_dropout=nn_config.get("rfeat_dropout", 0.0),
        conservation_dim=nn_config.get("conservation_dim", 8),
        conservation_alpha=nn_config.get("conservation_alpha", 0.05),
        conservation_alpha_max=nn_config.get("conservation_alpha_max", 0.1),
        conservation_dropout=nn_config.get("conservation_dropout", 0.1),
        use_pose_geom=nn_config.get("use_pose_geom", True),
        use_pose_chem=nn_config.get("use_pose_chem", True),
    ).to(target)


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999, device=None):
        self.decay = float(decay)
        self.ema = copy.deepcopy(unwrap_model(model)).eval()
        if device is not None:
            self.ema.to(device)
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        src_state = unwrap_model(model).state_dict()
        for k, v in self.ema.state_dict().items():
            src = src_state[k].detach()
            if v.dtype.is_floating_point:
                v.copy_(v * self.decay + src * (1.0 - self.decay))
            else:
                v.copy_(src)


def apply_ion_prior_dropout(rfeat: torch.Tensor, drop_prob: float = 0.0) -> torch.Tensor:
    ion_dim = int(nn_config.get("ion_coord_dim", 0))
    if drop_prob <= 0.0 or ion_dim <= 0 or rfeat.shape[-1] < ion_dim:
        return rfeat
    out = rfeat.clone()
    keep = torch.rand(out.shape[0], 1, 1, device=out.device, dtype=out.dtype) >= float(drop_prob)
    out[..., -ion_dim:] = out[..., -ion_dim:] * keep
    return out


def consistency_weight(cfg: dict, epoch: int) -> float:
    target = float(cfg.get("consistency_lambda", 0.0))
    start = int(cfg.get("consistency_start_epoch", 0))
    ramp = int(cfg.get("consistency_ramp_epochs", 0))
    if target <= 0.0 or epoch < start:
        return 0.0
    if ramp <= 0:
        return target
    return target * min(1.0, float(epoch - start + 1) / float(ramp))


def make_dataset(name_list, true_file: str) -> BindingDataset:
    use_pose = nn_config.get("use_pose_geom", True) or nn_config.get("use_pose_chem", True)
    return BindingDataset(
        name_list=name_list,
        proj_dir=nn_config["proj_dir"],
        lig_dict=nn_config["lig_dict"],
        true_file=true_file,
        pose_geom_dir=nn_config.get("pose_geom_dir") if use_pose else None,
        pose_geom_dim=nn_config.get("pose_geom_dim", 80),
        conservation_dir=nn_config.get("conservation_dir"),
        conservation_dim=nn_config.get("conservation_dim", 8),
    )


def _loader_kwargs(shuffle: bool) -> dict:
    num_workers = int(nn_config.get("num_workers", 0))
    kw = {"batch_size": nn_config["batch_size"], "shuffle": shuffle, "num_workers": num_workers}
    if num_workers > 0:
        kw["pin_memory"] = bool(nn_config.get("pin_memory", False) and torch.cuda.is_available())
        kw["persistent_workers"] = bool(nn_config.get("persistent_workers", False))
        kw["prefetch_factor"] = int(nn_config.get("prefetch_factor", 2))
    return kw


def write_run_manifest(model: nn.Module, seed: int, out_dir: Path) -> None:
    manifest = {
        "dataset": dataset,
        "experiment": nn_config.get("experiment_name"),
        "output_name": OUTPUT_NAME,
        "seed": int(seed),
        "trainable_parameters": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "use_pose_geom": bool(nn_config.get("use_pose_geom", True)),
        "use_pose_chem": bool(nn_config.get("use_pose_chem", True)),
        "ion_prior_dropout": float(nn_config.get("ion_prior_dropout", 0.0)),
        "rfeat_dim": int(nn_config["rfeat_dim"]),
        "ligand_dim": int(nn_config["ligand_dim"]),
        "hidden_dim": int(nn_config["hidden_dim"]),
        "num_layers": int(nn_config["num_layers"]),
        "batch_size": int(nn_config["batch_size"]),
        "learning_rate": float(nn_config["lr"]),
        "max_patience": int(nn_config["max_patience"]),
        "ema_decay": float(nn_config.get("ema_decay", 0.0)),
        "consistency_lambda": float(nn_config.get("consistency_lambda", 0.0)),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def compute_batch_loss(model, loss_fn, rfeat, ligand, xyz, pose_feat, cons_feat, mask, y_true, ema=None, cons_weight: float = 0.0):
    model.train()
    rfeat = apply_ion_prior_dropout(rfeat, drop_prob=nn_config.get("ion_prior_dropout", 0.0))
    logits = model(rfeat, ligand, xyz, mask, pose_geom_feat=pose_feat, conservation_feat=cons_feat)
    bce_loss = (loss_fn(logits, y_true) * mask).sum() / mask.sum().clamp(min=1)
    probs = logits.sigmoid()

    cons_loss = probs.new_tensor(0.0)
    if ema is not None and nn_config.get("use_ema_consistency", False) and cons_weight > 0.0:
        ema.ema.eval()
        with torch.no_grad():
            teacher_probs = ema.ema(rfeat, ligand, xyz, mask, pose_geom_feat=pose_feat, conservation_feat=cons_feat).sigmoid()
        cons_loss = (((probs - teacher_probs.detach()) ** 2) * mask).sum() / mask.sum().clamp(min=1)

    return bce_loss + cons_weight * cons_loss, probs, cons_loss


@torch.no_grad()
def evaluate_validation_aupr(model: nn.Module, valid_list) -> float:
    was_training = model.training
    model.eval()
    valid_data = make_dataset(valid_list, nn_config["valid_file"])
    loader = DataLoader(valid_data, collate_fn=valid_data.collate_fn, **_loader_kwargs(shuffle=False))
    scores, labels = [], []
    for batch in loader:
        batch = unpack_batch(batch)
        if batch is None:
            continue
        rfeat, ligand, xyz, pose_feat, cons_feat, mask, y_true = move_batch_to_device(batch, DEVICE)
        logits = model(rfeat, ligand, xyz, mask, pose_geom_feat=pose_feat, conservation_feat=cons_feat)
        scores.extend(torch.masked_select(logits, mask == 1).cpu().numpy())
        labels.extend(torch.masked_select(y_true, mask == 1).cpu().numpy())
    if was_training:
        model.train()
    return float(average_precision_score(labels, scores)) if labels else 0.0


def train_variant(train_list, valid_list, model: nn.Module, epochs: int = 70, fold_idx: int = 0) -> None:
    out_dir = Path(root_path) / "Output" / OUTPUT_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    model.to(DEVICE)

    train_data = make_dataset(train_list, nn_config["train_file"])
    train_loader = DataLoader(train_data, collate_fn=train_data.collate_fn, **_loader_kwargs(shuffle=True))
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = get_std_opt(len(train_list), nn_config["batch_size"], trainable_params, nn_config["hidden_dim"], nn_config["lr"])

    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model, device_ids=nn_config["device_ids"])

    ema = ModelEMA(model, decay=nn_config.get("ema_decay", 0.999), device=DEVICE) if nn_config.get("use_ema", True) else None
    resume_path = Path(nn_config.get("resume_checkpoint") or (out_dir / f"resume_fold{fold_idx}.pt"))
    start_epoch, best_aupr, patience = 0, 0.0, 0
    if nn_config.get("resume_training", False) and resume_path.exists():
        ckpt = torch.load(resume_path, map_location=DEVICE)
        unwrap_model(model).load_state_dict(ckpt["model_state"], strict=False)
        if ckpt.get("optimizer_state") is not None:
            optimizer.optimizer.load_state_dict(ckpt["optimizer_state"])
        if ema is not None and ckpt.get("ema_state") is not None:
            ema.ema.load_state_dict(ckpt["ema_state"])
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        best_aupr = float(ckpt.get("best_aupr", 0.0))
        patience = int(ckpt.get("patience", 0))

    for epoch in range(start_epoch, epochs):
        total_loss, total_cons, steps = 0.0, 0.0, 0
        train_scores, train_labels = [], []
        cons_w = consistency_weight(nn_config, epoch)
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}"):
            batch = unpack_batch(batch)
            if batch is None:
                continue
            rfeat, ligand, xyz, pose_feat, cons_feat, mask, y_true = move_batch_to_device(batch, DEVICE)
            optimizer.zero_grad()
            loss, probs, cons_loss = compute_batch_loss(
                model, loss_fn, rfeat, ligand, xyz, pose_feat, cons_feat, mask, y_true, ema=ema, cons_weight=cons_w
            )
            loss.backward()
            optimizer.step()
            if ema is not None:
                ema.update(model)
            total_loss += float(loss.item())
            total_cons += float(cons_loss.item())
            steps += 1
            train_scores.extend(torch.masked_select(probs.detach(), mask == 1).cpu().numpy())
            train_labels.extend(torch.masked_select(y_true.detach(), mask == 1).cpu().numpy())

        train_aupr = float(average_precision_score(train_labels, train_scores)) if train_labels else 0.0
        eval_model = ema.ema if ema is not None else model
        val_aupr = evaluate_validation_aupr(eval_model, valid_list) if valid_list is not None else 0.0
        cons_alpha = float(unwrap_model(eval_model).conservation_alpha_value().detach().cpu().item())
        log_line = (
            f"Epoch {epoch} Loss: {total_loss / max(steps, 1):.6f} Cons: {total_cons / max(steps, 1):.6f} "
            f"ConsW: {cons_w:.4f} ConsMixA: {cons_alpha:.4f} Train AUPR: {train_aupr:.6f} Valid EMA AUPR: {val_aupr:.6f}"
        )
        print(log_line, flush=True)
        with open(out_dir / "train.log", "a", encoding="utf-8") as f:
            f.write(log_line + "\n")

        if val_aupr > best_aupr:
            best_aupr, patience = val_aupr, 0
            torch.save(unwrap_model(eval_model).state_dict(), out_dir / f"fold{fold_idx}.ckpt")
        else:
            patience += 1

        if nn_config.get("save_resume_checkpoint", True):
            torch.save(
                {
                    "model_state": unwrap_model(model).state_dict(),
                    "optimizer_state": optimizer.optimizer.state_dict(),
                    "ema_state": ema.ema.state_dict() if ema is not None else None,
                    "epoch": epoch,
                    "best_aupr": best_aupr,
                    "patience": patience,
                },
                resume_path,
            )
        if valid_list is not None and patience >= nn_config["max_patience"]:
            break


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a PLB-SiteFusion model variant.")
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--seed", type=int, default=int(os.environ.get("PLB_SITEFUSION_SEED", "11")))
    parser.add_argument("--fold", type=int, default=0)
    args = parser.parse_args()

    set_all_seed(args.seed)
    print(f"[RUN_CONFIG] dataset={dataset} output={OUTPUT_NAME} seed={args.seed} device={DEVICE}", flush=True)
    train_list = read_data_list(nn_config["train_file"], skew=1)
    valid_list = read_data_list(nn_config["valid_file"], skew=1)
    out_dir = Path(root_path) / "Output" / OUTPUT_NAME
    model = build_model()
    write_run_manifest(model, args.seed, out_dir)
    train_variant(train_list, valid_list, model, epochs=args.epochs, fold_idx=args.fold)


if __name__ == "__main__":
    main()
