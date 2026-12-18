"""사람이 읽기 쉬운 학습 진행 로그.

Lightning 의 tqdm 진행바는 non-tty(nohup) 에서 파일에 남지 않는다.
대신 N 스텝마다 한 줄씩 고정 포맷으로 찍는다.
"""
import time
from pytorch_lightning.callbacks import Callback


def _hms(sec):
    sec = int(max(sec, 0))
    h, m, s = sec // 3600, (sec % 3600) // 60, sec % 60
    return f"{h:d}:{m:02d}:{s:02d}"


class TrainingProgressLogger(Callback):
    def __init__(self, every_n_steps=100):
        super().__init__()
        self.every = every_n_steps
        self.t_epoch = None
        self.t_run = None
        self.epoch_times = []

    def on_train_start(self, trainer, pl_module):
        self.t_run = time.time()
        n = trainer.num_training_batches
        pl_module.print(
            f"[RUN ] 학습 시작 | epoch당 {n} step | 최대 {trainer.max_epochs} epoch "
            f"| batch_size={pl_module.cfg.train.batch_size}"
        )

    def on_train_epoch_start(self, trainer, pl_module):
        self.t_epoch = time.time()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = batch_idx + 1
        total = trainer.num_training_batches
        if step % self.every and step != total:
            return
        el = time.time() - self.t_epoch
        rate = step / el if el > 0 else 0.0
        eta = (total - step) / rate if rate > 0 else 0.0
        loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
        loss = f"{float(loss):.4f}" if loss is not None else "n/a"
        pl_module.print(
            f"[STEP] ep {trainer.current_epoch:>2d} | {step:>5d}/{total} "
            f"({step/total*100:5.1f}%) | loss {loss} | {rate:5.2f} it/s "
            f"| 경과 {_hms(el)} | 남은 {_hms(eta)}"
        )

    def on_train_epoch_end(self, trainer, pl_module):
        dur = time.time() - self.t_epoch
        self.epoch_times.append(dur)
        avg = sum(self.epoch_times) / len(self.epoch_times)
        left = (trainer.max_epochs - trainer.current_epoch - 1) * avg
        pl_module.print(
            f"[EPOCH] {trainer.current_epoch} 완료 | 소요 {_hms(dur)} "
            f"| 평균 {_hms(avg)} | 전체 경과 {_hms(time.time() - self.t_run)} "
            f"| 남은 예상 {_hms(left)}"
        )
