"""Word-embedding 붕괴(R-6) 계측용 콜백.

재학습 실험 전용. 매 epoch 끝에 BERT word-embedding 행렬의
'죽은 행' 비율을 기록한다.

주의 — 죽은 행 판정 기준:
    배포 체크포인트의 죽은 행은 **정확한 0 이 아니라 비정규수(denormal, ~1e-39)** 다.
    따라서 `(W.abs().sum(dim=1) == 0)` 으로 세면 0 개가 나온다(측정 실패).
    L2 norm 도 float32 로 계산하면 제곱에서 언더플로가 나므로 float64 로 올려서 잰다.
"""
import os
import csv
import torch
from pytorch_lightning.callbacks import Callback

DEAD_THRESH = 1e-6   # row L2 norm < 이 값이면 '죽음'


def word_embedding_matrix(pl_module):
    """학습 중인 모델에서 BERT word-embedding 행렬을 찾아 반환."""
    bb = getattr(pl_module, 'backbone_model', None) or pl_module.CARZero_model
    return bb.text_encoder.model.embeddings.word_embeddings.weight


def dead_stats(W, thresh=DEAD_THRESH):
    n = W.detach().float().double().norm(dim=1)   # float64 로 승격 후 norm
    V = n.numel()
    dead = int((n < thresh).sum().item())
    return {
        "vocab": V,
        "dead": dead,
        "alive": V - dead,
        "dead_ratio": dead / V,
        "norm_min": float(n.min()),
        "norm_median": float(n.median()),
        "norm_mean": float(n.mean()),
        "norm_max": float(n.max()),
    }


class EmbeddingCollapseMonitor(Callback):
    """매 epoch 끝(및 학습 시작 시점)에 어휘 사망률을 CSV 로 남긴다."""

    def __init__(self, out_dir, thresh=DEAD_THRESH):
        super().__init__()
        self.out_path = os.path.join(out_dir, "embedding_collapse.csv")
        self.thresh = thresh
        self._header_written = os.path.exists(self.out_path)

    def _record(self, trainer, pl_module, tag):
        if trainer.global_rank != 0:
            return
        try:
            W = word_embedding_matrix(pl_module)
        except AttributeError:
            return
        s = dead_stats(W, self.thresh)
        row = {"tag": tag, "epoch": trainer.current_epoch,
               "global_step": trainer.global_step, **s}

        with open(self.out_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not self._header_written:
                w.writeheader()
                self._header_written = True
            w.writerow(row)

        pl_module.print(
            f"[EMB] {tag} epoch={trainer.current_epoch} step={trainer.global_step} "
            f"dead={s['dead']}/{s['vocab']} ({s['dead_ratio']*100:.2f}%) "
            f"norm(min/med/max)={s['norm_min']:.3g}/{s['norm_median']:.3g}/{s['norm_max']:.3g}"
        )
        pl_module.log("emb/dead_ratio", s["dead_ratio"], rank_zero_only=True)
        pl_module.log("emb/alive", float(s["alive"]), rank_zero_only=True)

    def on_train_start(self, trainer, pl_module):
        self._record(trainer, pl_module, "start")

    def on_train_epoch_end(self, trainer, pl_module):
        self._record(trainer, pl_module, "epoch_end")
