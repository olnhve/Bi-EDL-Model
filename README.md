# Bi-EDL: 학습 코드와 base0 / trbase 모델

이 저장소에 들어 있는 것:

- **base0** 모델을 학습한 코드 (환자 단위 S2b 분할, 시드 14)
- 가중치 한 개 (base0, 마지막 epoch)
- 이 가중치로 점수를 내는 추론 코드 두 개: **baseline** (기존 추론 경로)과 **trbase** (학습 경로)

> 공개한 가중치는 MICCAI 2026 논문 표의 체크포인트가 **아니다.** 논문 체크포인트는 NIH 공식 분할과 영상 단위
> 검증 분할로 학습했다. base0는 같은 모델과 같은 손실로, 환자 단위 분할에서 다시 학습한 모델이다.

## 저장소 구성

```
CARZero/                 백본, fusion 모듈, 텍스트 · 영상 인코더
finetune/                LightningModule (MCQEDLLightModel), 데이터셋, 데이터 모듈, 기록용 콜백
train.py                 base0 학습
configs/base0.yaml       base0 학습 설정
splits/split_S2b.csv     환자 단위 분할 (Image Index, Patient ID, split)
infer_baseline.py        추론, baseline 구성 (기존 추론 경로)
infer_trbase.py          추론, trbase 구성 (학습 경로)
infer_common.py          공통 함수 (분할 읽기, 가중치 불러오기, EDL 출력 계산)
```

## baseline과 trbase의 차이

두 코드는 같은 가중치를 쓴다. 다른 것은 문장 28개의 점수를 계산하고 합치는 방식뿐이다.

| | baseline (`infer_baseline.py`) | trbase (`infer_trbase.py`) |
|---|---|---|
| 코드 경로 | `CARZero.get_mcq_dqn_similarities` (논문 평가에 쓴 원래 코드) | `MCQEDLLightModel.fusion_forward` (손실을 학습한 경로) |
| I2T Key | 문장 전역 토큰 + 단어 토큰 | 단어 토큰만 |
| I2T attention 마스크 | 실제 토큰만 보임 | 없음 (패딩 포함 97칸 전부 보임) |
| T2I Key | 영상 전역 토큰 + 패치 196개 | 패치 196개만 |
| 토큰화 | `process_text` (소문자, 구두점 제거) | 원래 문장에 `AutoTokenizer` |
| 결합 점수 *z* | 0.5 · i2t + 0.5 · t2i | (i2t / e<sup>τ_I2T</sup> + t2i / e<sup>τ_T2I</sup>) / 2 |

두 구성 모두 α± = softplus(*z*±) + 1, *p* = α⁺ / (α⁺ + α⁻), *U* = 2 / (α⁺ + α⁻)이고, *z*⁺ > *z*⁻이면 양성으로 판정한다.
문장은 14개 질환마다 "There is {질환}." / "There is no {질환}."이다.

### S2b 검증 분할 결과 (영상 9,120장, 14개 질환)

| | AUROC (p), 14질환 평균 | 민감도, 14질환 평균 | 특이도, 14질환 평균 | 예측 양성 | FN | FP |
|---|---|---|---|---|---|---|
| baseline | 0.8425 | 0.220 | 0.965 | 6,452 | 3,999 | 3,932 |
| trbase | 0.8622 | 0.711 | 0.794 | 29,191 | 1,078 | 23,750 |

두 코드를 공개한 가중치 파일로 `--split val`을 주어 실행하면 이 값이 출력된다.

## 환경 설정

```bash
pip install -r requirements.txt
```

Python 3.9, torch 2.3.0, pytorch-lightning 2.6.0, transformers 4.37.2, RTX 3090 Ti(24 GB) 한 장에서 확인했다.
BERT 인코더와 토크나이저(`Laihaoran/BioClinicalMPBERT`)는 처음 실행할 때 Hugging Face Hub에서 내려받는다.

**데이터.** NIH ChestX-ray14를 아래 구조로 둔다.

```
/path/to/NIH/Data_Entry_2017.csv
/path/to/NIH/images_001/images/*.png ... images_012/images/*.png
```

**분할.** `splits/split_S2b.csv`는 영상 112,120장 전부를 train / val / test에 배정한다. 분할 사이에 환자가 겹치지 않는다.

| 분할 | 영상 수 | 환자 수 |
|---|---|---|
| train | 80,670 | 22,185 |
| val | 9,120 | 2,465 |
| test | 22,330 | 6,155 |

## 가중치

`bi-edl_base0_epoch019.pt` (1.01 GB, md5 `ccccf0b7a98e77fc0e37f67d3eaf7c4e`): Releases 페이지에서 내려받는다.
TODO: 링크 추가. 받은 파일은 `weights/`에 둔다. 파일 안에는 `state_dict`(백본 텐서, fp32), `epoch`, `global_step`이 있고,
`torch.load(..., weights_only=True)`로 불러올 수 있다.

추론에는 이 파일만 있으면 된다. 사전학습된 CARZero / M3AE 파일은 추론에 필요 없다.

## 추론

저장소 최상위 폴더에서 실행한다.

```bash
python infer_baseline.py --weights weights/bi-edl_base0_epoch019.pt --data_path /path/to/NIH --split val --out outputs/val_baseline.npz
python infer_trbase.py   --weights weights/bi-edl_base0_epoch019.pt --data_path /path/to/NIH --split val --out outputs/val_trbase.npz
```

출력 `.npz`에는 `i2t`, `t2i` (N, 28; 온도 보정 전 원점수), `z` (N, 28), `alpha_pos`, `alpha_neg`, `p`, `U`, `pred` (N, 14),
`y`, `image_index`, `patient_id`가 들어 있다. 28개 열 중 0–13은 긍정문, 14–27은 부정문이고, 질환 순서는
`infer_common.CLASS_NAMES`를 따른다. trbase의 판정과 불확실성은 0.5 · i2t + 0.5 · t2i가 아니라 `z`로 계산해야 한다.

## 학습

학습은 사전학습된 CARZero 가중치에서 시작한다. 아래 두 파일을 `pretrain_model/`에 둔다.

- `pretrain_model/CARZero_best_model.ckpt` (CARZero). TODO: 출처 링크 추가
- `pretrain_model/VITB-16-M3AE_last.ckpt` (ViT-B/16 M3AE 초기값, 모델을 만들 때 불러옴). TODO: 출처 링크 추가

```bash
WANDB_MODE=offline python train.py --data_path /path/to/NIH --cfg_path configs/base0.yaml
```

설정(`configs/base0.yaml`): lr 1e-5, Adam(weight decay 1e-6), lam 50, edl_weight 0.1, 16-mixed precision,
micro-batch 32 × gradient accumulation 2(실효 batch 64), 20 epoch, early stopping 없음, 시드 14. 체크포인트는 2 epoch마다
저장하고 `last.ckpt`도 남긴다. **공개한 모델은 마지막 epoch(번호 19)이다.** 체크포인트를 고르는 데 검증 분할을 쓰지 않았고,
학습 중에는 S2b test 분할을 쓰지 않는다. base0 학습에는 RTX 3090 Ti 한 장으로 8.4시간이 걸렸다.

참고:

- batch 64는 24 GB GPU에 들어가지 않아 32 × 2로 나눴다. 문장→영상 객관식 손실은 micro-batch 안에서 보기를 뽑기 때문에,
  누적 방식이 batch 64와 완전히 같지는 않다.
- 간단한 실행 확인: `BIEDL_SMOKE=2 BIEDL_OUT=/tmp/smoke python train.py --data_path ...`는 train / val을 2 batch씩만 돈다.

## 출처

백본 코드는 CARZero를 바탕으로 한다. TODO: 링크와 라이선스 추가.
