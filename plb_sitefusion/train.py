from torch.utils.data import DataLoader
from .readData import readData
from .utils import *
import torch
from torch import nn
from .model import PLBSiteFusion
from .func_help import setALlSeed, get_std_opt
from tqdm import tqdm
from .config import nn_config, dataset, root_path
import os
import copy
import json
import pandas as pd

DEVICE = torch.device('cuda:0')
OUTPUT_NAME = nn_config.get('output_name', dataset)


def unpack_batch(batch):
    if batch is None:
        return None
    batch = list(batch)
    if len(batch) < 5:
        raise ValueError(f'Unexpected batch length: {len(batch)}')

    rfeat, ligand, xyz = batch[:3]
    mask, y_true = batch[-2:]
    pose_geom_feat = None
    conservation_feat = None
    pose_dim = int(nn_config.get('pose_geom_dim', 80))
    conservation_dim = int(nn_config.get('conservation_dim', 8))
    for item in batch[3:-2]:
        width = int(item.shape[-1])
        if width == pose_dim and pose_geom_feat is None:
            pose_geom_feat = item
        elif width == conservation_dim and conservation_feat is None:
            conservation_feat = item
        else:
            raise ValueError(f'Unexpected optional feature shape: {tuple(item.shape)}')
    return rfeat, ligand, xyz, pose_geom_feat, conservation_feat, mask, y_true


def move_batch_to_device(batch, device):
    out = []
    for x in batch:
        if torch.is_tensor(x):
            out.append(x.to(device))
        elif isinstance(x, tuple):
            out.append(tuple(v.to(device) if torch.is_tensor(v) else v for v in x))
        elif hasattr(x, 'to') and x is not None:
            out.append(x.to(device))
        else:
            out.append(x)
    return out


def build_model():
    return PLBSiteFusion(
        rfeat_dim=nn_config['rfeat_dim'],
        ligand_dim=nn_config['ligand_dim'],
        hidden_dim=nn_config['hidden_dim'],
        heads=nn_config['heads'],
        augment_eps=nn_config['augment_eps'],
        rbf_num=nn_config['rbf_num'],
        top_k=nn_config['top_k'],
        attn_drop=nn_config['attn_drop'],
        dropout=nn_config['dropout'],
        num_layers=nn_config['num_layers'],
        pose_dim=nn_config['pose_geom_dim'],
        rfeat_hidden_dim=nn_config.get('rfeat_hidden_dim', None),
        rfeat_dropout=nn_config.get('rfeat_dropout', 0.0),
        conservation_dim=nn_config.get('conservation_dim', 8),
        conservation_alpha=nn_config.get('conservation_alpha', 0.05),
        conservation_alpha_max=nn_config.get('conservation_alpha_max', 0.1),
        conservation_dropout=nn_config.get('conservation_dropout', 0.1),
        use_pose_geom=nn_config.get('use_pose_geom', True),
        use_pose_chem=nn_config.get('use_pose_chem', True),
    ).to(DEVICE)


def write_run_manifest(model, seed):
    manifest = {
        'dataset': dataset,
        'experiment': nn_config.get('experiment_name'),
        'output_name': OUTPUT_NAME,
        'seed': int(seed),
        'trainable_parameters': int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        'use_pose_geom': bool(nn_config.get('use_pose_geom', True)),
        'use_pose_chem': bool(nn_config.get('use_pose_chem', True)),
        'ion_prior_dropout': float(nn_config.get('ion_prior_dropout', 0.0)),
        'rfeat_dim': int(nn_config['rfeat_dim']),
        'ligand_dim': int(nn_config['ligand_dim']),
        'hidden_dim': int(nn_config['hidden_dim']),
        'num_layers': int(nn_config['num_layers']),
        'batch_size': int(nn_config['batch_size']),
        'learning_rate': float(nn_config['lr']),
        'max_patience': int(nn_config['max_patience']),
        'ema_decay': float(nn_config.get('ema_decay', 0.0)),
        'consistency_lambda': float(nn_config.get('consistency_lambda', 0.0)),
    }
    path = os.path.join(root_path, 'Output', OUTPUT_NAME, 'run_manifest.json')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write('\n')



class ModelEMA:
    def __init__(self, model, decay=0.999, device=None):
        self.decay = float(decay)
        self.ema = copy.deepcopy(model)
        self.ema.eval()
        if device is not None:
            self.ema.to(device)
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        ema_state = self.ema.state_dict()
        model_state = unwrap_model(model).state_dict()
        for k, v in ema_state.items():
            src = model_state[k].detach()
            if v.dtype.is_floating_point:
                v.copy_(v * self.decay + src * (1.0 - self.decay))
            else:
                v.copy_(src)


def unwrap_model(model):
    return model.module if isinstance(model, nn.DataParallel) else model


def get_conservation_alpha(model):
    m = unwrap_model(model)
    alpha = m.conservation_alpha_value()
    return float(alpha.detach().cpu().item())


def checkpoint_path(fold_idx):
    return f'{root_path}/Output/{OUTPUT_NAME}/resume_fold{fold_idx}.pt'


def save_training_checkpoint(path, model, optimizer, ema, epoch, best_aupr, patience, train_losses, val_auprs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    checkpoint = {
        'model_state': unwrap_model(model).state_dict(),
        'optimizer_state': optimizer.optimizer.state_dict() if hasattr(optimizer, 'optimizer') else optimizer.state_dict(),
        'epoch': epoch,
        'best_aupr': best_aupr,
        'patience': patience,
        'train_losses': train_losses,
        'val_auprs': val_auprs,
        'ema_state': unwrap_model(ema.ema).state_dict() if ema is not None else None,
    }
    torch.save(checkpoint, path)


def load_optimizer_state_dict(optimizer, state):
    if state is None:
        return
    if hasattr(optimizer, 'optimizer'):
        optimizer.optimizer.load_state_dict(state)
    else:
        optimizer.load_state_dict(state)


def maybe_load_training_checkpoint(path, model, optimizer, ema):
    if not path or not os.path.exists(path):
        return 0, 0.0, 0, [], []

    checkpoint = torch.load(path, map_location=DEVICE)
    incompatible = unwrap_model(model).load_state_dict(checkpoint['model_state'], strict=False)
    if incompatible.missing_keys:
        print(f'[WARN] Missing keys when resuming: {incompatible.missing_keys}')
    if incompatible.unexpected_keys:
        print(f'[WARN] Ignored unexpected keys when resuming: {incompatible.unexpected_keys}')
    load_optimizer_state_dict(optimizer, checkpoint.get('optimizer_state'))
    if ema is not None and checkpoint.get('ema_state') is not None:
        unwrap_model(ema.ema).load_state_dict(checkpoint['ema_state'])

    start_epoch = int(checkpoint.get('epoch', -1)) + 1
    best_aupr = float(checkpoint.get('best_aupr', 0.0))
    patience = int(checkpoint.get('patience', 0))
    train_losses = list(checkpoint.get('train_losses', []))
    val_auprs = list(checkpoint.get('val_auprs', []))
    print(f'Resumed training from {path}: start_epoch={start_epoch}, best_aupr={best_aupr:.6f}, patience={patience}')
    return start_epoch, best_aupr, patience, train_losses, val_auprs



def forward_with_extra(model, rfeat, ligand, xyz, mask, pose_geom_feat=None, conservation_feat=None):
    out = model(
        rfeat,
        ligand,
        xyz,
        mask,
        pose_geom_feat=pose_geom_feat,
        conservation_feat=conservation_feat,
    )
    return out


def apply_ion_prior_dropout(rfeat, drop_prob=0.0):
    drop_prob = float(drop_prob)
    ion_dim = int(nn_config.get('ion_coord_dim', 0))
    if drop_prob <= 0.0 or ion_dim <= 0 or rfeat.shape[-1] < ion_dim:
        return rfeat

    out = rfeat.clone()
    keep = torch.rand(out.shape[0], 1, 1, device=out.device, dtype=out.dtype) >= drop_prob
    out[..., -ion_dim:] = out[..., -ion_dim:] * keep
    return out


def consistency_weight(cfg, epoch):
    target = float(cfg.get('consistency_lambda', 0.0))
    start_epoch = int(cfg.get('consistency_start_epoch', 0))
    ramp_epochs = int(cfg.get('consistency_ramp_epochs', 0))
    if target <= 0.0 or epoch < start_epoch:
        return 0.0
    if ramp_epochs <= 0:
        return target
    progress = min(1.0, float(epoch - start_epoch + 1) / float(ramp_epochs))
    return target * progress


def compute_batch_loss(
    model,
    loss_fn,
    rfeat,
    ligand,
    xyz,
    pose_geom_feat,
    conservation_feat,
    mask,
    y_true,
    ema=None,
    cons_weight=0.0,
):
    model.train()
    rfeat = apply_ion_prior_dropout(
        rfeat,
        drop_prob=nn_config.get('ion_prior_dropout', 0.0),
    )
    logits = forward_with_extra(
        model,
        rfeat,
        ligand,
        xyz,
        mask,
        pose_geom_feat=pose_geom_feat,
        conservation_feat=conservation_feat,
    )
    bce_loss = loss_fn(logits, y_true) * mask
    bce_loss = bce_loss.sum() / mask.sum().clamp(min=1)
    probs = logits.sigmoid()

    consistency_loss = probs.new_tensor(0.0)
    if ema is not None and nn_config.get('use_ema_consistency', False) and cons_weight > 0.0:
        ema.ema.eval()
        with torch.no_grad():
            teacher_logits = forward_with_extra(
                ema.ema,
                rfeat,
                ligand,
                xyz,
                mask,
                pose_geom_feat=pose_geom_feat,
                conservation_feat=conservation_feat,
            )
            teacher_probs = teacher_logits.sigmoid()
        consistency_loss = ((probs - teacher_probs.detach()) ** 2 * mask).sum()
        consistency_loss = consistency_loss / mask.sum().clamp(min=1)

    loss = bce_loss + cons_weight * consistency_loss
    return loss, probs, consistency_loss


def make_dataset(name_list, true_file):
    use_pose = nn_config.get('use_pose_geom', True) or nn_config.get('use_pose_chem', True)
    return readData(
        name_list=name_list,
        proj_dir=nn_config['proj_dir'],
        lig_dict=nn_config['lig_dict'],
        true_file=true_file,
        pose_geom_dir=nn_config.get('pose_geom_dir', None) if use_pose else None,
        pose_geom_dim=nn_config.get('pose_geom_dim', 5),
        conservation_dir=nn_config.get('conservation_dir'),
        conservation_dim=nn_config.get('conservation_dim', 8),
    )


def dataloader_kwargs(shuffle, num_workers=None):
    num_workers = nn_config.get('num_workers', 0) if num_workers is None else num_workers
    kwargs = {
        'batch_size': nn_config['batch_size'],
        'shuffle': shuffle,
        'num_workers': num_workers,
    }
    if num_workers > 0:
        kwargs['pin_memory'] = nn_config.get('pin_memory', False)
        kwargs['persistent_workers'] = nn_config.get('persistent_workers', False)
        kwargs['prefetch_factor'] = nn_config.get('prefetch_factor', 2)
    return kwargs


def valid(model, valid_list, fold_idx=0):
    was_training = model.training
    model.eval()
    valid_data = make_dataset(valid_list, nn_config['valid_file'])
    valid_loader = DataLoader(
        valid_data,
        collate_fn=valid_data.collate_fn,
        **dataloader_kwargs(shuffle=False),
    )
    all_y_score, all_y_true = [], []
    with torch.no_grad():
        for batch in valid_loader:
            batch = unpack_batch(batch)
            if batch is None:
                continue
            rfeat, ligand, xyz, pose_geom_feat, conservation_feat, mask, y_true = move_batch_to_device(batch, DEVICE)
            logits = forward_with_extra(
                model,
                rfeat,
                ligand,
                xyz,
                mask,
                pose_geom_feat=pose_geom_feat,
                        conservation_feat=conservation_feat,
            )
            logits = torch.masked_select(logits, mask == 1)
            y_true = torch.masked_select(y_true, mask == 1)
            all_y_score.extend(logits.cpu().detach().numpy())
            all_y_true.extend(y_true.cpu().detach().numpy())
    aupr = average_precision_score(all_y_true, all_y_score)
    if was_training:
        model.train()
    return aupr


def train(train_list, valid_list=None, model=None, epochs=50, fold_idx=0):
    model.to(DEVICE)

    train_data = make_dataset(train_list, nn_config['train_file'])
    train_loader = DataLoader(
        train_data,
        collate_fn=train_data.collate_fn,
        **dataloader_kwargs(shuffle=True),
    )

    loss_fn = nn.BCEWithLogitsLoss(reduction='none')
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if len(trainable_params) == 0:
        raise RuntimeError('No trainable parameters.')
    optimizer = get_std_opt(len(train_list), nn_config['batch_size'], trainable_params, nn_config['hidden_dim'], nn_config['lr'])
    v_max_aupr, patience = 0.0, 0
    train_losses, val_auprs = [], []

    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model, device_ids=nn_config['device_ids'])

    ema = None
    if nn_config.get('use_ema', True):
        ema = ModelEMA(model, decay=nn_config.get('ema_decay', 0.999), device=DEVICE)

    resume_path = nn_config.get('resume_checkpoint') or checkpoint_path(fold_idx)
    start_epoch = 0
    if nn_config.get('resume_training', True):
        start_epoch, v_max_aupr, patience, train_losses, val_auprs = maybe_load_training_checkpoint(
            resume_path,
            model,
            optimizer,
            ema,
        )

    for epoch in range(start_epoch, epochs):
        all_loss, all_consistency_loss, all_cnt = 0.0, 0.0, 0
        train_y_score, train_y_true = [], []
        model.train()
        cons_weight = consistency_weight(nn_config, epoch)
        for batch in tqdm(train_loader):
            batch = unpack_batch(batch)
            if batch is None:
                continue
            rfeat, ligand, xyz, pose_geom_feat, conservation_feat, mask, y_true = move_batch_to_device(batch, DEVICE)
            optimizer.zero_grad()
            loss, probs, consistency_loss = compute_batch_loss(
                model,
                loss_fn,
                rfeat,
                ligand,
                xyz,
                pose_geom_feat,
                conservation_feat,
                mask,
                y_true,
                ema=ema,
                cons_weight=cons_weight,
            )
            all_loss += loss.item()
            all_consistency_loss += consistency_loss.item()
            all_cnt += 1
            train_y_score.extend(torch.masked_select(probs.detach(), mask == 1).cpu().numpy())
            train_y_true.extend(torch.masked_select(y_true.detach(), mask == 1).cpu().numpy())
            loss.backward()
            optimizer.step()
            if ema is not None:
                ema.update(model)

        epoch_loss = all_loss / max(all_cnt, 1)
        epoch_consistency_loss = all_consistency_loss / max(all_cnt, 1)
        train_aupr = average_precision_score(train_y_true, train_y_score) if train_y_true else 0.0
        train_losses.append(epoch_loss)

        if valid_list is not None:
            eval_model = ema.ema if ema is not None else model
            v_aupr = valid(eval_model, valid_list, fold_idx)
            val_auprs.append(v_aupr)
            eval_name = 'EMA' if ema is not None else 'Raw'
            cons_mix_str = f" ConsMixA: {get_conservation_alpha(eval_model):.4f}"
            log_line = (
                f'Epoch {epoch} Loss: {epoch_loss:.6f} '
                f'Cons: {epoch_consistency_loss:.6f} '
                f'ConsW: {cons_weight:.4f}'
                f'{cons_mix_str}'
                f' '
                f'Train AUPR: {train_aupr:.6f} '
                f'Valid {eval_name} AUPR: {v_aupr:.6f}'
            )
            print(log_line)
            appendText(f'{root_path}/Output/{OUTPUT_NAME}/train.log', log_line + '\n')
            if v_aupr > v_max_aupr:
                v_max_aupr = v_aupr
                patience = 0
                save_model = unwrap_model(eval_model)
                torch.save(save_model.state_dict(), f'{root_path}/Output/{OUTPUT_NAME}/fold{fold_idx}.ckpt')
            else:
                patience += 1
            if nn_config.get('save_resume_checkpoint', True):
                save_training_checkpoint(
                    resume_path,
                    model,
                    optimizer,
                    ema,
                    epoch,
                    v_max_aupr,
                    patience,
                    train_losses,
                    val_auprs,
                )
            if patience >= nn_config['max_patience']:
                break
        elif nn_config.get('save_resume_checkpoint', True):
            log_line = (
                f'Epoch {epoch} Loss: {epoch_loss:.6f} '
                f'Cons: {epoch_consistency_loss:.6f} '
                f'ConsW: {cons_weight:.4f} '
                f'Train AUPR: {train_aupr:.6f}'
            )
            print(log_line)
            appendText(f'{root_path}/Output/{OUTPUT_NAME}/train.log', log_line + '\n')
            save_training_checkpoint(
                resume_path,
                model,
                optimizer,
                ema,
                epoch,
                v_max_aupr,
                patience,
                train_losses,
                val_auprs,
            )
    return train_losses, val_auprs


def load_models(model_path):
    models = []
    for fold in range(1):
        state_dict = torch.load(os.path.join(model_path, f'fold{fold}.ckpt'), map_location=DEVICE)
        model = build_model()
        incompatible = model.load_state_dict(state_dict, strict=False)
        if incompatible.missing_keys:
            print(f'[WARN] Missing keys when loading fold{fold}: {incompatible.missing_keys}')
        if incompatible.unexpected_keys:
            print(f'[WARN] Ignored unexpected keys when loading fold{fold}: {incompatible.unexpected_keys}')
        model.eval()
        models.append(model)
    return models


def eval_loader(models, loader):
    all_y_score, all_y_true = [], []
    with torch.no_grad():
        for batch in loader:
            batch = unpack_batch(batch)
            if batch is None:
                continue
            rfeat, ligand, xyz, pose_geom_feat, conservation_feat, mask, y_true = move_batch_to_device(batch, DEVICE)
            probs = []
            for model in models:
                logits = forward_with_extra(
                    model,
                    rfeat,
                    ligand,
                    xyz,
                    mask,
                    pose_geom_feat=pose_geom_feat,
                                conservation_feat=conservation_feat,
                )
                probs.append(torch.sigmoid(logits))
            probs = torch.stack(probs, dim=0).mean(dim=0)
            probs = torch.masked_select(probs, mask == 1)
            y_true = torch.masked_select(y_true, mask == 1)
            all_y_score.extend(probs.cpu().detach().numpy())
            all_y_true.extend(y_true.cpu().detach().numpy())
    return all_y_true, all_y_score


if __name__ == '__main__':
    seed = int(os.environ.get('PLB_SITEFUSION_SEED', '11'))
    setALlSeed(seed)
    print(f'[RUN_CONFIG] dataset={dataset} output={OUTPUT_NAME} seed={seed}', flush=True)
    train_list = readDataList(nn_config['train_file'], skew=1)
    valid_list = readDataList(nn_config['valid_file'], skew=1)
    makeDir(f'{root_path}/Output/{OUTPUT_NAME}/')

    d = make_dataset(train_list[:20], nn_config['train_file'])
    item = None
    for i in range(len(d)):
        item = d[i]
        if item is not None:
            break
    if item is not None:
        for x in item:
            if hasattr(x, 'shape'):
                print(x.shape)
            else:
                print(type(x))

    model = build_model()
    write_run_manifest(model, seed)
    train(train_list, valid_list, model, epochs=70, fold_idx=0)

    model_path = f'{root_path}/Output/{OUTPUT_NAME}/'
    print(model_path)
    print(nn_config['pdb_class'])
    models = load_models(model_path)

    valid_data = make_dataset(valid_list, nn_config['valid_file'])
    valid_loader = DataLoader(valid_data, batch_size=nn_config['batch_size'], shuffle=False, collate_fn=valid_data.collate_fn)
    print(f'valid data length: {len(valid_data)}')
    all_y_true, all_y_score = eval_loader(models, valid_loader)
    best_threshold, best_mcc, best_pred = getBestThreshold(all_y_true, all_y_score)
    appendText(f'{model_path}/Best_Threshold.txt', f'{best_threshold} {best_mcc}\n')

    df = pd.DataFrame(columns=['ligand', 'Rec', 'SPE', 'Acc', 'Pre', 'F1', 'MCC', 'AUC', 'AUPR'])
    test_label_dir = f'{root_path}/{dataset}/label/test/'
    for ionic_file in os.listdir(test_label_dir):
        ionic = ionic_file.split('.')[0]
        test_list = readDataList(os.path.join(test_label_dir, ionic_file), skew=1)
        test_data = make_dataset(test_list, os.path.join(test_label_dir, ionic_file))
        test_loader = DataLoader(test_data, batch_size=nn_config['batch_size'], shuffle=False, collate_fn=test_data.collate_fn)
        print(f'{ionic} test data length: {len(test_data)}')
        y_true, y_score = eval_loader(models, test_loader)
        data_dict = calEval(y_true, y_score, best_th=best_threshold)
        data_dict['ligand'] = ionic
        df = pd.concat([df, pd.DataFrame(data_dict, index=[0])], ignore_index=True)
    df.to_csv(f'{model_path}test.csv', index=False)
    print(df)
