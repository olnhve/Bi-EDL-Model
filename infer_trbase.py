#!/usr/bin/env python3
"""Bi-EDL inference, trbase configuration (training path). Same weights as infer_baseline.py.

Scores are computed by the training code itself (finetune/finetuning_lightening.py, MCQEDLLightModel), i.e. exactly
the path used for the training loss and for validation during training:
  - text: MCQEDLLightModel.toks (AutoTokenizer on the original prompts, padded to 97 tokens), no I2T attention mask
  - I2T key = word tokens only; T2I key = 196 image patches only (MCQEDLLightModel.fusion_forward)
  - images: NIHDataset + test transform (same pixels as process_img)
  - combined score z = (i2t / exp(tau_I2T) + t2i / exp(tau_T2I)) / 2   (= MCQEDLLightModel.inference / edl_forward)

Use z for decisions and uncertainty in this configuration; 0.5 * i2t + 0.5 * t2i drops the learned temperatures.

Outputs (npz): i2t, t2i (N, 28) raw scores (no tau), z (N, 28), alpha_pos, alpha_neg, p, U, pred (N, 14), y,
image_index, patient_id, i2t_tau, t2i_tau. Columns 0-13 = "There is {disease}.", 14-27 = "There is no {disease}.".

Usage (from the repository root):
  python infer_trbase.py --weights weights/bi-edl_base0_epoch019.pt --data_path /path/to/NIH --split val \
      --out outputs/val_trbase.npz
"""
import os
import sys
import json
import time
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from omegaconf import OmegaConf

import infer_common as C


def main(a):
    from CARZero import builder
    from finetune.finetuning_dataset import NIHDataset
    from finetune.finetuning_lightening import MCQEDLLightModel

    dev = a.device if torch.cuda.is_available() else 'cpu'
    cfg = OmegaConf.load(a.cfg)
    df, pid = C.build_split_df(a.data_path, a.split_file, a.split)
    print(f'{a.split}: {len(df)} images', flush=True)

    bb = C.load_backbone(a.weights, cfg, dev)
    model = MCQEDLLightModel(cfg, backbone_model=bb).to(dev).eval()
    ds = NIHDataset(df, cfg, transform=builder.build_transformation(cfg, 'test'))
    dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=False, num_workers=a.workers, pin_memory=True)

    t0 = time.time()
    I, T, Y = [], [], []
    with torch.no_grad():
        txt_l, txt_g, _ = model.text_forward()
        for b in dl:
            img_l, img_g = model.image_forward(b)
            i2t, t2i = model.fusion_forward(img_l, img_g, txt_l, txt_g)
            I.append(i2t.float().cpu()); T.append(t2i.float().cpu()); Y.append(b['label'][:, :14].numpy())
            print(f'\r  {sum(len(x) for x in I)}/{len(ds)}', end='', flush=True)
    print(f'  ({time.time() - t0:.0f}s)')
    i2t, t2i = torch.cat(I), torch.cat(T)
    ti = bb.i2t_tau.detach().float().cpu()
    tt = bb.t2i_tau.detach().float().cpu()
    z = ((i2t / torch.exp(ti) + t2i / torch.exp(tt)) / 2).numpy().astype(np.float32)
    i2t, t2i = i2t.numpy(), t2i.numpy()
    y = np.concatenate(Y).astype(np.int32)
    assert (y == df[C.CLASS_NAMES].to_numpy(np.int32)).all(), 'label order mismatch'
    out = C.edl_outputs(z)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, i2t=i2t, t2i=t2i, z=z, **out, y=y, image_index=df['Image Index'].to_numpy(),
                        patient_id=pid, prompts=np.array(model.prompts), input_ids=model.toks['input_ids'].numpy(),
                        i2t_tau=float(ti.reshape(-1)[0]), t2i_tau=float(tt.reshape(-1)[0]),
                        config='trbase (training path): z = (i2t / exp(tau_I2T) + t2i / exp(tau_T2I)) / 2')
    print(f'saved {a.out}  (tau_I2T {float(ti.reshape(-1)[0]):.6f}, tau_T2I {float(tt.reshape(-1)[0]):.6f})')
    print(json.dumps(C.summary(y, out), indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True, help='bi-edl_base0_epoch019.pt (or a Lightning .ckpt)')
    ap.add_argument('--data_path', required=True, help='NIH ChestX-ray14 root (Data_Entry_2017.csv, images*/images/*.png)')
    ap.add_argument('--cfg', default='configs/base0.yaml')
    ap.add_argument('--split_file', default='splits/split_S2b.csv')
    ap.add_argument('--split', default='val', choices=['train', 'val', 'test'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--device', default='cuda:0')
    main(ap.parse_args())
