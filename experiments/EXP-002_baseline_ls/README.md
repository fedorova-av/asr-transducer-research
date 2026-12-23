# EXP-002 · Fast Conformer Transducer Large LS

**Дата:** 2026-12-18 · **Статус:** test-other завершён; test-clean не оценивался.

## 01 · Гипотеза и критерий успеха

Воспроизвести результат Fast Conformer RNN-T в [Table 4](https://arxiv.org/pdf/2305.05084): WER 4,99% на LibriSpeech test-other (greedy).

## 02 · Что изменилось

- **Base configuration:** [`fast-conformer_transducer_bpe.yaml`](https://github.com/NVIDIA-NeMo/Speech/blob/main/examples/asr/conf/fastconformer/fast-conformer_transducer_bpe.yaml) ([версия сравнения: `7a9b3ff`](https://github.com/NVIDIA-NeMo/Speech/blob/7a9b3ffd953fd47e2ed011c036776a2ea9556407/examples/asr/conf/fastconformer/fast-conformer_transducer_bpe.yaml)).
- **Pretrained checkpoint:** [`stt_en_fastconformer_transducer_large_ls`](https://catalog.ngc.nvidia.com/orgs/nvidia/nemo/models/stt_en_fastconformer_transducer_large_ls/1.0.0), LibriSpeech.
- **Архитектура:** по сравнению конфигураций основные параметры совпадают с YAML: encoder 17 × 512, 8 heads, subsampling ×8, kernel 9; LSTM 1 × 640; Joint 640. Веса и модель при оценке не изменяли.

**Отличия сохранённой конфигурации checkpoint от Base YAML**

| Параметр | Base YAML | EXP-002 checkpoint |
|---|---|---|
| Корпус обучения | Задаётся манифестом | LibriSpeech |
| `tokenizer.dir` | `???` | `/ws/tokenizers/convergence/tokenizer_spe_unigram_v1024` |
| `train_ds.batch_size` | 16 | 32 |
| `rnnt_reduction` | `mean_volume` | `mean_batch` |

`optim.lr=0.005` и `optim.sched.min_lr=0.0005` совпадают. Значения — поля checkpoint, а не настройки нашего инференса (batch 16). Источник: [восстановленный NeMo config](restored_config.yaml) и [Base YAML](../../configs/fast-conformer_transducer_bpe.yaml).

## 03 · Requirements

| Параметр | Значение |
|---|---|
| Среда | HSE HPC · `nemo312` |
| Python | 3.12.16 |
| PyTorch / Torchaudio | 2.11.0+cu126 |
| CUDA / cuDNN | 12.6 / 91002 |
| NeMo | 3.1.0+7a9b3ff |
| GPU | 1 × Tesla V100-SXM2-32GB |
| Зависимости | [requirements.txt](../../requirements/requirements.txt) · [HPC snapshot](../../requirements/requirements-lock.txt) · [run environment](environment.json) |

## 04 · Условия обучения и оценки

| Параметр | Значение |
|---|---|
| Модель | Fast Conformer Large + LSTM predictor + RNN-T Joint |
| Токенизатор | SentencePiece Unigram, 1 024 токена |
| Данные | LibriSpeech test-other, 2 939 записей (5,341547 h) |
| Декодирование | `greedy_batch`, `max_symbols=10` |
| Batch size | 16 |
| Run / Slurm job | `EXP-002/run-01` / `4654851` |

Seed 42, num_workers 4; lowercase + collapse whitespace. RTF — синхронизированный `model.transcribe()` после smoke warmup, без загрузки модели. Явный precision override отсутствует в скрипте.

## 05 · Результаты

| Метрика | Table 4 | EXP-002 |
|---|---:|---:|
| WER test-other, % ↓ | 4,99 | **4,99016** |
| WER test-clean, % ↓ | — | — |
| CER test-other, % ↓ | — | 2,10370 |
| RTF ↓ | — | 0,001391 |
| Inference, s | — | 26,743984 |
| Throughput, × realtime | — | 719,024 |
| Throughput, utt/s | — | 109,894 |
| Peak GPU allocated, GiB | — | 1,30732 |
| Peak GPU reserved, GiB | — | 1,51953 |

Ошибки: substitutions/deletions/insertions = 2 105 / 243 / 264; пустых предсказаний — 0. Скорость и память — инференс test-other.

## 06 · Вывод и решение

- WER test-other воспроизведён при округлении до двух знаков: 4,99%.
- EXP-001 даёт WER 3,8018% на том же split; разница +1,1883 п. п. для Large LS. Обучающие корпуса различаются.
- Далее: EXP-003 (обучение с нуля на LibriSpeech 960h).

## 07 · Воспроизведение

[config.yaml](config.yaml) · [metrics.json](metrics.json) · [requirements.txt](../../requirements/requirements.txt)

- Скрипт: [evaluate_asr_ls.py](../../scripts/evaluate_asr_ls.py) · [Slurm шаблон](../../slurm/exp002_baseline_ls.sbatch).
- Результаты HPC: `~/codec-ssl/experiments/EXP-002_baseline_ls/results/4654851/`.
- Манифест: `data/manifests/test-other.json`.
- NeMo: [7a9b3ff](https://github.com/NVIDIA-NeMo/Speech/tree/7a9b3ffd953fd47e2ed011c036776a2ea9556407).
- Checkpoint SHA256: `c396af9aafb1dd5a7f3ab21542ec64e0137f537806e7a3234dcafc7f74f78ab7`.
- Источники: [Fast Conformer (2023), Table 4](https://arxiv.org/abs/2305.05084) · [NVIDIA NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/nemo/models/stt_en_fastconformer_transducer_large_ls/1.0.0).

`config.yaml` — сводка параметров оценки. `metrics.json`, [архитектура и SHA256](architecture.json), [restored config](restored_config.yaml), [decoding](decoding.yaml) и [run environment](environment.json) получены из артефактов job 4654851; SHA256 скрипта совпадает. HPC hostname удалён. Повторный запуск не проводился.

Для повторной оценки: поместить checkpoint по пути из `config.yaml`, подготовить манифест командой `python scripts/prepare_librispeech.py --data-root /path/to/LibriSpeech`; из корня проекта в GPU-окружении выполнить `python scripts/evaluate_asr_ls.py`.
