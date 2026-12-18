"""Shared helpers for infer_baseline.py and infer_trbase.py.

- build_split_df: NIH ChestX-ray14 labels from Data_Entry_2017.csv (same substring rule as train.py)
  restricted to one split of the split file. Row order = Data_Entry order (same as train.py build_dfs).
- load_backbone: builds the Bi-EDL backbone and loads a Bi-EDL checkpoint. Every backbone key must be
  present in the checkpoint, so the pretrained CARZero / M3AE files are NOT needed for inference
  (their weights would be overwritten anyway).
- edl_outputs: Beta-EDL quantities from a combined score z (N, 28): [:, :14] presence, [:, 14:] absence.
"""
import os
import hashlib
from glob import glob

import numpy as np
import pandas as pd
import torch

CLASS_NAMES = ['Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration', 'Mass', 'Nodule', 'Pneumonia',
               'Pneumothorax', 'Consolidation', 'Edema', 'Emphysema', 'Fibrosis', 'Pleural Thickening', 'Hernia']
LABEL_COLS = CLASS_NAMES + ['No Finding']


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def build_split_df(data_path, split_file, split):
    """Columns = [Image Index, Path, 14 diseases, No Finding] (NIHDataset reads row.iloc[2:] as the label)."""
    df = pd.read_csv(os.path.join(data_path, 'Data_Entry_2017.csv'))
    df['Finding Labels'] = df['Finding Labels'].str.replace('_', ' ', regex=False)
    df = df[['Image Index', 'Finding Labels']]
    img_path = {os.path.basename(x): x for x in glob(os.path.join(data_path, 'images*', '*', '*.png'))}
    df['Path'] = df['Image Index'].map(img_path)
    for name in LABEL_COLS:
        df[name] = df['Finding Labels'].apply(lambda x, n=name: 1 if n in x else 0)
    df = df.drop(columns=['Finding Labels'])

    sp = pd.read_csv(split_file)
    df = df.merge(sp[['Image Index', 'Patient ID', 'split']], on='Image Index', how='left', validate='one_to_one')
    assert df['split'].notna().all(), 'split file does not cover every image in Data_Entry_2017.csv'
    out = df[df['split'] == split].reset_index(drop=True)
    assert len(out) > 0, f'no images for split {split!r}'
    assert out['Path'].notna().all(), f'{int(out["Path"].isna().sum())} images not found under {data_path}/images*/*/'
    pid = out.pop('Patient ID').to_numpy()
    out = out.drop(columns=['split'])
    return out[['Image Index', 'Path'] + LABEL_COLS], pid


def load_backbone(weights_path, cfg, device):
    """Bi-EDL backbone (CARZero dqn_wo_self_atten_gl_mlp_multi) with every key loaded from weights_path.

    Model construction normally reads ./pretrain_model/VITB-16-M3AE_last.ckpt (ViT init) and CARZero.load_CARZero
    reads ./pretrain_model/CARZero_best_model.ckpt. Both are skipped here because the Bi-EDL checkpoint holds every
    backbone key; the assert below enforces that.
    """
    from easydict import EasyDict
    from CARZero import builder
    from CARZero.models import transformer_backbones as tb

    orig = tb.load_weight
    tb.load_weight = lambda model, path: model      # skip the M3AE init (overwritten below)
    try:
        backbone = builder.build_CARZero_dqn_wo_self_atten_gl_mlp_multi_model(EasyDict(cfg)).to(device)
    finally:
        tb.load_weight = orig

    try:                                            # released .pt file: tensors and plain values only
        sd = torch.load(weights_path, map_location='cpu', weights_only=True)['state_dict']
    except Exception:                               # full Lightning .ckpt (contains OmegaConf objects)
        sd = torch.load(weights_path, map_location='cpu', weights_only=False)['state_dict']
    prefixes = [p for p in ('backbone_model.', 'CARZero_model.') if any(k.startswith(p) for k in sd)]
    assert len(prefixes) == 1, f'cannot determine key prefix: {prefixes}'
    p = prefixes[0]
    target = backbone.state_dict()
    filtered = {k[len(p):]: v for k, v in sd.items() if k.startswith(p) and k[len(p):] in target}
    missing, _ = backbone.load_state_dict(filtered, strict=False)
    assert not missing and len(filtered) == len(target), f'missing backbone keys: {sorted(missing)[:10]}'
    print(f'loaded {len(filtered)}/{len(target)} backbone tensors from {weights_path}', flush=True)
    return backbone.to(device).eval()


def softplus(x):
    return np.logaddexp(0.0, x)


def edl_outputs(z):
    """alpha± = softplus(z±) + 1, p = alpha+ / S, U = 2 / S, prediction = z+ > z-."""
    zp, zn = z[:, :14].astype(np.float64), z[:, 14:].astype(np.float64)
    ap, an = softplus(zp) + 1.0, softplus(zn) + 1.0
    S = ap + an
    return dict(alpha_pos=ap.astype(np.float32), alpha_neg=an.astype(np.float32),
                p=(ap / S).astype(np.float32), U=(2.0 / S).astype(np.float32), pred=(zp > zn).astype(np.int8))


def summary(y, out):
    """Macro (mean over the 14 diseases) AUROC of p, sensitivity / specificity of z+ > z-; pooled counts; median U."""
    from sklearn.metrics import roc_auc_score
    ks = [k for k in range(14) if 0 < y[:, k].sum() < len(y)]
    pred = out['pred'].astype(bool); pos = y.astype(bool)
    auc = np.mean([roc_auc_score(y[:, k], out['p'][:, k]) for k in ks])
    sens = np.mean([(pred[:, k] & pos[:, k]).sum() / pos[:, k].sum() for k in ks])
    spec = np.mean([(~pred[:, k] & ~pos[:, k]).sum() / (~pos[:, k]).sum() for k in ks])
    return dict(n=len(y), macro_auroc_p=float(auc), macro_sensitivity=float(sens), macro_specificity=float(spec),
                pred_pos=int(pred.sum()), FN=int((~pred & pos).sum()), FP=int((pred & ~pos).sum()),
                U_median=float(np.median(out['U'])))
