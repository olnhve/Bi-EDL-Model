#!/usr/bin/env python3
"""Bi-EDL inference, baseline configuration (inference path).

This is the path used by the original Bi-EDL evaluation (inference.py of the paper code):
  - text: backbone.process_text (lower-cased, punctuation removed), I2T attention mask = real tokens only
  - I2T key = [sentence global token, word tokens]; T2I key = [image global token, 196 patches]
    (CARZero.get_mcq_dqn_similarities)
  - images: backbone.process_img (test transform)
  - combined score z = alpha * i2t + (1 - alpha) * t2i, alpha = model parameter (0.5 in the released weights)

Outputs (npz): i2t, t2i (N, 28) raw scores, z (N, 28), alpha_pos, alpha_neg, p, U, pred (N, 14), y, image_index, patient_id.
Columns 0-13 = "There is {disease}.", 14-27 = "There is no {disease}.".

Usage (from the repository root):
  python infer_baseline.py --weights weights/bi-edl_base0_epoch019.pt --data_path /path/to/NIH --split val \
      --out outputs/val_baseline.npz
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

import CARZero
import infer_common as C

_DISEASE = ['Atelectasis', 'Cardiomegaly', 'Pleural Effusion', 'Pulmonary Infiltration', 'Pulmonary Mass',
            'Lung Nodule', 'Pneumonia', 'Pneumothorax', 'Pulmonary Consolidation', 'Pulmonary Edema',
            'Pulmonary Emphysema', 'Fibrosis', 'Pleural Thickening', 'Hernia']
PROMPTS = [f'There is {d}.' for d in _DISEASE] + [f'There is no {d}.' for d in _DISEASE]   # same as training


def main(a):
    dev = a.device if torch.cuda.is_available() else 'cpu'
    cfg = OmegaConf.load(a.cfg)
    df, pid = C.build_split_df(a.data_path, a.split_file, a.split)
    y = df[C.CLASS_NAMES].to_numpy(np.int32)
    print(f'{a.split}: {len(df)} images', flush=True)

    bb = C.load_backbone(a.weights, cfg, dev)
    alpha = float(bb.alpha.detach().float().cpu().reshape(-1)[0])
    paths = df['Path'].tolist()
    t0 = time.time()
    I, T = [], []
    with torch.no_grad():
        txt = bb.process_text(PROMPTS, dev)
        for s in range(0, len(paths), a.bs):
            chunk = paths[s:s + a.bs]
            imgs = bb.process_img(chunk, dev)
            assert imgs.shape[0] == len(chunk), 'process_img skipped an image'
            i2t, t2i = CARZero.get_mcq_dqn_similarities(bb, imgs, txt, similarity_type='both', mode=None, seperate=True)
            I.append(i2t); T.append(t2i)
            print(f'\r  {min(s + a.bs, len(paths))}/{len(paths)}', end='', flush=True)
    print(f'  ({time.time() - t0:.0f}s)')
    i2t, t2i = np.concatenate(I).astype(np.float32), np.concatenate(T).astype(np.float32)
    z = (alpha * i2t + (1 - alpha) * t2i).astype(np.float32)
    out = C.edl_outputs(z)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, i2t=i2t, t2i=t2i, z=z, **out, y=y, image_index=df['Image Index'].to_numpy(),
                        patient_id=pid, prompts=np.array(PROMPTS), fusion_alpha=alpha,
                        config='baseline (inference path): z = alpha * i2t + (1 - alpha) * t2i')
    print(f'saved {a.out}')
    print(json.dumps(C.summary(y, out), indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True, help='bi-edl_base0_epoch019.pt (or a Lightning .ckpt)')
    ap.add_argument('--data_path', required=True, help='NIH ChestX-ray14 root (Data_Entry_2017.csv, images*/images/*.png)')
    ap.add_argument('--cfg', default='configs/base0.yaml')
    ap.add_argument('--split_file', default='splits/split_S2b.csv')
    ap.add_argument('--split', default='val', choices=['train', 'val', 'test'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--bs', type=int, default=128)
    ap.add_argument('--device', default='cuda:0')
    main(ap.parse_args())
