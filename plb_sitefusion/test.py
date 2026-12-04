import os

import pandas as pd
import torch
from torch.utils.data import DataLoader

from .config import dataset, nn_config, root_path
from .train import build_model, forward_with_extra, make_dataset, move_batch_to_device, unpack_batch
from .utils import calEval, getLigBind, readDataList


DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def _load_state_dict(model, path):
    state_dict = torch.load(path, map_location=DEVICE)
    if any(k.startswith('module.') for k in state_dict.keys()):
        state_dict = {k.replace('module.', '', 1): v for k, v in state_dict.items()}
    incompatible = model.load_state_dict(state_dict, strict=False)
    if incompatible.missing_keys:
        print(f'[WARN] Missing keys when loading {path}: {incompatible.missing_keys}')
    if incompatible.unexpected_keys:
        print(f'[WARN] Ignored unexpected keys when loading {path}: {incompatible.unexpected_keys}')
    return model


def load_models(model_path, folds=5):
    models = []
    for fold in range(folds):
        path = os.path.join(model_path, f'fold{fold}.ckpt')
        print(f'Loading fold{fold}: {path}')
        model = _load_state_dict(build_model().to(DEVICE), path)
        model.eval()
        models.append(model)
    return models


def predict(models, model_path):
    rows = []
    for ionic in getLigBind():
        test_list = readDataList(f'{root_path}/{dataset}/label/test/{ionic}.fa', skew=1)
        test_data = make_dataset(test_list, nn_config['test_file'])
        test_loader = DataLoader(
            test_data,
            batch_size=nn_config['batch_size'],
            shuffle=False,
            collate_fn=test_data.collate_fn,
        )
        print(f'{ionic} test data length: {len(test_data)}')
        all_y_score, all_y_true = [], []
        with torch.no_grad():
            for batch in test_loader:
                batch = unpack_batch(batch)
                if batch is None:
                    continue
                (
                    rfeat,
                    ligand,
                    xyz,
                    pose_geom_feat,
                    conservation_feat,
                    mask,
                    y_true,
                ) = move_batch_to_device(batch, DEVICE)
                logits = []
                for model in models:
                    out = forward_with_extra(
                        model,
                        rfeat,
                        ligand,
                        xyz,
                        mask,
                        pose_geom_feat=pose_geom_feat,
                        conservation_feat=conservation_feat,
                    )
                    out = out.sigmoid()
                    logits.append(out)
                probs = torch.stack(logits, dim=0).mean(dim=0)
                probs = torch.masked_select(probs, mask == 1)
                y_true = torch.masked_select(y_true, mask == 1)
                all_y_score.extend(probs.cpu().detach().numpy())
                all_y_true.extend(y_true.cpu().detach().numpy())

        data_dict = calEval(all_y_true, all_y_score, f'{model_path}/{ionic}.log')
        data_dict['ligand'] = ionic
        rows.append(data_dict)

    df = pd.DataFrame(rows, columns=['ligand', 'Rec', 'SPE', 'Acc', 'Pre', 'F1', 'MCC', 'AUC', 'AUPR'])
    df.to_csv(f'{model_path}/test.csv', index=False)


if __name__ == '__main__':
    model_path = f"{root_path}/Output/{nn_config.get('output_name', dataset)}/"
    print(model_path)
    print(nn_config['pdb_class'])
    models = load_models(model_path, folds=5)
    predict(models, model_path)
