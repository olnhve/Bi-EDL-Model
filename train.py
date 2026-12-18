"""Bi-EDL training on the S2b patient-level split (the "base0" model; trbase uses the same weights).
Run from the repository root:
    WANDB_MODE=offline python train.py --data_path /path/to/NIH --cfg_path configs/base0.yaml

Requires ./pretrain_model/CARZero_best_model.ckpt and ./pretrain_model/VITB-16-M3AE_last.ckpt (see README).
Model, losses, scheduler and fusion path are unchanged from the original Bi-EDL train.py. Differences:
  1. Split: train / val from cfg.b0.split_file (S2b, patient-level). Labels from Data_Entry_2017.csv
     (15 columns, same substring rule as the original). The S2b test split is not used during training
     (test_df is empty, trainer.test() is not called).
  2. Batch: cfg.train.batch_size (micro-batch 32) x cfg.b0.accumulate_grad_batches (2) = effective batch 64
     (batch 64 does not fit on a 24 GB GPU). Note: the T2I MCQ loss samples choices inside each micro-batch,
     so accumulation is not exactly equivalent to batch 64.
  3. No EarlyStopping; 20 epochs. Checkpoints every 2 epochs (index 1, 3, ..., 19) + last + best val/mean_auroc.
     The released model is the last epoch (index 19).
  4. Output: cfg.b0.out_dir (aborts if it exists). wandb (offline) + CSVLogger.
  5. B0Meter callback: peak GPU memory, time per batch, number of non-finite losses (logging only).
Smoke test: BIEDL_SMOKE=n (n train / val batches), BIEDL_SMOKE_EPOCHS, BIEDL_BS, BIEDL_ACCUM, BIEDL_OUT.
"""
import os
import sys
import json
import time
import math
import hashlib
import argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # finetune/, CARZero/
import torch
import pandas as pd
import numpy as np
from glob import glob

from omegaconf import OmegaConf
import pytorch_lightning as pl
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning.trainer import Trainer
from pytorch_lightning.callbacks import (
    Callback,
    ModelCheckpoint,
    LearningRateMonitor,
)
from pytorch_lightning.loggers import WandbLogger
from finetune.progress_logger import TrainingProgressLogger
from finetune.embedding_monitor import EmbeddingCollapseMonitor
from pytorch_lightning.strategies import DDPStrategy
from finetune.finetuning_lightening import MCQEDLLightModel
from finetune.finetuning_dm import NIHDataModule

CLASS_NAME = ['Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration', 'Mass', 'Nodule', 'Pneumonia', 'Pneumothorax',
              'Consolidation', 'Edema', 'Emphysema', 'Fibrosis', 'Pleural Thickening', 'Hernia', 'No Finding']


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


def build_dfs(cfg, data_path):
    """train.py:33-41의 Data_Entry 처리 그대로 + S2b 분할. 열 순서 = [Image Index, Path, 15 라벨] (데이터셋 71행 row.iloc[2:])."""
    path = os.path.join(data_path, 'Data_Entry_2017.csv')
    df = pd.read_csv(path)
    df['Finding Labels'] = df['Finding Labels'].str.replace('_', ' ', regex=False)
    df = df[['Image Index', 'Finding Labels']]
    img_path = {os.path.basename(x): x for x in glob(os.path.join(data_path, 'images*', '*', '*.png'))}
    df['Path'] = df['Image Index'].map(img_path)
    for name in CLASS_NAME:
        df[name] = df['Finding Labels'].apply(lambda x: 1 if name in x else 0)
    df = df.drop(columns=['Finding Labels'])

    assert md5(cfg.b0.split_file) == cfg.b0.split_md5, 'split md5 불일치'
    sp = pd.read_csv(cfg.b0.split_file)
    df = df.merge(sp[['Image Index', 'split']], on='Image Index', how='left', validate='one_to_one')
    assert df['split'].notna().all() and df['Path'].notna().all()
    train_df = df[df['split'] == 'train'].drop(columns=['split']).reset_index(drop=True)
    val_df = df[df['split'] == 'val'].drop(columns=['split']).reset_index(drop=True)
    test_df = train_df.iloc[:0].copy()     # S2b test는 열지 않는다
    return train_df, val_df, test_df


class B0Meter(Callback):
    """계측만 한다. epoch마다 <out_dir>/b0_meter.jsonl에 한 줄: batch당 시간, train·val 소요, GPU 최대 메모리, 유한하지 않은 손실 수."""

    def __init__(self, out_dir):
        super().__init__()
        self.path = os.path.join(out_dir, 'b0_meter.jsonl')

    def on_train_epoch_start(self, trainer, pl_module):
        torch.cuda.reset_peak_memory_stats()
        self.t0 = time.time(); self.t_last = None; self.dts = []; self.nonfinite = 0; self.nb = 0; self.val_s = 0.0

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        t = time.time()
        if self.t_last is not None: self.dts.append(t - self.t_last)
        self.t_last = t
        loss = outputs.get('loss') if isinstance(outputs, dict) else outputs
        self.nb += 1
        if loss is None or not torch.isfinite(loss.detach()).all(): self.nonfinite += 1

    def on_validation_epoch_start(self, trainer, pl_module):
        self.tv = time.time()

    def on_validation_epoch_end(self, trainer, pl_module):
        if hasattr(self, 't0'): self.val_s += time.time() - self.tv

    def on_train_epoch_end(self, trainer, pl_module):
        if trainer.global_rank != 0: return
        d = np.array(self.dts[1:]) if len(self.dts) > 1 else np.array(self.dts)   # 첫 간격(워밍업) 제외
        row = dict(epoch=trainer.current_epoch, global_step=trainer.global_step,
                   lam=min(1.0, (trainer.current_epoch + 1) / pl_module.cfg.train.lam),
                   n_batches=self.nb, nonfinite_loss=self.nonfinite,
                   sec_per_batch_mean=float(d.mean()) if len(d) else None,
                   sec_per_batch_median=float(np.median(d)) if len(d) else None,
                   epoch_sec=time.time() - self.t0, val_sec=self.val_s,
                   max_mem_alloc_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
                   max_mem_reserved_gb=torch.cuda.max_memory_reserved() / 2 ** 30,
                   time=time.strftime('%Y-%m-%d %H:%M:%S'))
        with open(self.path, 'a') as f: f.write(json.dumps(row) + '\n')
        pl_module.print(f'[B0] {json.dumps(row)}')


def main(cfg, data_path) :
    train_df, val_df, test_df = build_dfs(cfg, data_path)

    dm = NIHDataModule(
        cfg,
        root=data_path,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
    )

    _smoke = os.environ.get('BIEDL_SMOKE')
    _limit = {}
    if _smoke:
        n = int(_smoke)
        _limit = dict(limit_train_batches=n, limit_val_batches=n)
        cfg.lightning.trainer.max_epochs = int(os.environ.get('BIEDL_SMOKE_EPOCHS', '1'))
        if os.environ.get('BIEDL_BS'): cfg.train.batch_size = int(os.environ['BIEDL_BS'])
        if os.environ.get('BIEDL_ACCUM'): cfg.b0.accumulate_grad_batches = int(os.environ['BIEDL_ACCUM'])
        print('!'*70); print(f'!!  SMOKE MODE: limit_*_batches={n}, epochs={cfg.lightning.trainer.max_epochs} — 실제 학습 아님'); print('!'*70)
    else:
        assert not any(os.environ.get(k) for k in ('BIEDL_BS', 'BIEDL_ACCUM', 'BIEDL_TESTBS', 'BIEDL_SMOKE_EPOCHS', 'BIEDL_OUT')), \
            '본 학습에서는 환경변수로 설정을 바꾸지 않는다'
    _accum = int(cfg.b0.accumulate_grad_batches)
    assert cfg.train.batch_size * _accum == cfg.b0.effective_batch_size or _smoke

    model = MCQEDLLightModel(cfg)

    log_path = os.environ.get('BIEDL_OUT') if _smoke else cfg.b0.out_dir
    assert log_path and not os.path.exists(log_path), f'{log_path} 이미 있음 — 덮어쓰지 않고 중단'
    os.makedirs(log_path)
    config_save_path = os.path.join(log_path, "config.yaml")
    OmegaConf.save(cfg, config_save_path)

    wandb_logger = WandbLogger(
        project=cfg.project,      # 프로젝트 이름
        name=cfg.name,            # 실험 이름
        save_dir=log_path,        # 저장 경로
        log_model=False                              # 모델 저장 여부
    )
    csv_logger = pl_loggers.CSVLogger(save_dir=log_path, name='csv', version='')

    trainer = Trainer(
        precision=cfg.lightning.trainer.precision,
        **_limit,
        accumulate_grad_batches=_accum,
        accelerator="gpu",
        devices=cfg.lightning.trainer.gpus,
        max_epochs=cfg.lightning.trainer.max_epochs,
        logger=[wandb_logger, csv_logger],
        strategy=DDPStrategy(find_unused_parameters=True),

        callbacks=[
            ModelCheckpoint(
            monitor="val/mean_auroc",
            dirpath=os.path.join(log_path, "checkpoints", "best"),
            filename="best_model",
            save_top_k=1,
            mode="max",),
            LearningRateMonitor(logging_interval="step"),
            ModelCheckpoint(dirpath=os.path.join(log_path, "checkpoints"),
                            filename="epoch{epoch:03d}", auto_insert_metric_name=False,
                            save_top_k=-1, every_n_epochs=2, save_last=True),
            EmbeddingCollapseMonitor(out_dir=log_path),
            TrainingProgressLogger(every_n_steps=20),
            B0Meter(out_dir=log_path),
        ],
    )

    trainer.fit(
        model,
        datamodule=dm,
        ckpt_path=None,
    )
    # S2b test는 확인 단계 전까지 열지 않는다 → trainer.test() 호출 없음
    print(f"[B0] fit 종료 {time.strftime('%Y-%m-%d %H:%M:%S')}")

if __name__ == "__main__" :
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True, help="NIH 데이터셋 루트 경로")
    parser.add_argument("--cfg_path", type=str, default="configs/base0.yaml", help="설정 파일 경로")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.cfg_path)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(cfg.train.seed)
    np.random.seed(cfg.train.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.train.seed)
    main(cfg, args.data_path)
