# EXP-001 · Fast Conformer Transducer Large

**Дата:** 2026-12-18 · **Статус:** test-other завершён; test-clean не подтверждён.

## 01 · Гипотеза и критерий успеха

Проверить pretrained checkpoint на LibriSpeech test-other (greedy): 3,79% в [Table 5](https://arxiv.org/abs/2305.05084), 3,80% в model card NVIDIA.

## 02 · Что изменилось

- **Base configuration:** [`fast-conformer_transducer_bpe.yaml`](https://github.com/NVIDIA-NeMo/Speech/blob/main/examples/asr/conf/fastconformer/fast-conformer_transducer_bpe.yaml) ([версия сравнения: `7a9b3ff`](https://github.com/NVIDIA-NeMo/Speech/blob/7a9b3ffd953fd47e2ed011c036776a2ea9556407/examples/asr/conf/fastconformer/fast-conformer_transducer_bpe.yaml)).
- **Pretrained checkpoint:** [`nvidia/stt_en_fastconformer_transducer_large`](https://huggingface.co/nvidia/stt_en_fastconformer_transducer_large), NeMo ASRSET 3.0.
- **Архитектура:** основные параметры совпадают с YAML: encoder 17 × 512, 8 heads, DW-striding, kernel 9; LSTM 1 × 640; Joint 640. Веса и модель при оценке не изменяли.

**Отличия сохранённой конфигурации checkpoint от Base YAML**

| Параметр | Base YAML | EXP-001 checkpoint |
|---|---|---|
| Корпус обучения | Задаётся манифестом | NeMo ASRSET 3.0 |
| `tokenizer.dir` | `???` | `/tokenizers/NeMo_ASR_SET/English/asr_set_3.0/tokenizer_spe_unigram_v1024` |
| `train_ds.batch_size` | 16 | 1 |
| `optim.lr` | `0.005` | `0.0025` |
| `optim.sched.min_lr` | `0.0005` | `1e-6` |

`tokenizer.type=bpe` и `rnnt_reduction=mean_volume` совпадают. Значения — поля checkpoint, а не доказательство фактического batch size обучения NVIDIA и не настройки нашего инференса (batch 16). Источник: [восстановленный NeMo config](restored_config.yaml), выгруженный с HPC, и [Base YAML](../../configs/fast-conformer_transducer_bpe.yaml).

## 03 · Requirements

| Параметр | Значение |
|---|---|
| Среда | HSE HPC · `nemo312` |
| Python | 3.12.16 |
| PyTorch / CUDA | 2.11.0+cu126 / 12.6 |
| NeMo | 3.1.0+7a9b3ff |
| GPU | 1 × Tesla V100-SXM2-32GB |
| Зависимости | [requirements.txt](../../requirements/requirements.txt) · [HPC snapshot](../../requirements/requirements-lock.txt) · [run environment](environment.json) |

## 04 · Условия обучения и оценки

| Параметр | Значение |
|---|---|
| Модель | Fast Conformer Large + LSTM predictor + RNN-T Joint |
| Токенизатор | SentencePiece Unigram, 1 024 токена (model card) |
| Данные | LibriSpeech test-other, 2 939 записей |
| Декодирование | `greedy_batch`, `max_symbols=10` |
| Batch size | 16 |
| Run / Slurm job | `EXP-001/run-01` / `4654848` |

Seed 42, num_workers 4; lowercase + collapse whitespace. RTF — синхронизированный `model.transcribe()` после smoke warmup, без загрузки модели. Явный precision override отсутствует в скрипте.

## 05 · Результаты

| Метрика | Table 5 | [NVIDIA model card](https://huggingface.co/nvidia/stt_en_fastconformer_transducer_large) | EXP-001 |
|---|---:|---:|---:|
| WER test-other, % ↓ | 3,79 | 3,80 | **3,8018** |
| WER test-clean, % ↓ | — | 1,80 | — |
| CER test-other, % ↓ | — | — | 1,4698 |
| RTF ↓ | — | — | 0,001713 |
| Inference, s | — | — | 32,9389 |
| Throughput, × realtime | — | — | 583,795 |
| Peak GPU allocated, GiB | — | — | 1,307 |
| Peak GPU reserved, GiB | — | — | 1,520 |

Скорость и память — инференс test-other. — нет результата.

## 06 · Вывод и решение

- WER test-other совпадает с model card при округлении до двух знаков; отличие от Table 5 составляет +0,01185 п. п.
- Test-clean ещё не оценён. Обучение не проводилось.
- Далее: EXP-002 (Large LS).

## 07 · Воспроизведение

[config.yaml](config.yaml) · [metrics.json](metrics.json) · [requirements.txt](../../requirements/requirements.txt)

- Скрипт: [evaluate_asr.py](../../scripts/evaluate_asr.py) · [Slurm шаблон](../../slurm/exp001_baseline.sbatch).
- Результаты HPC: `~/codec-ssl/experiments/EXP-001_baseline/results/4654848/`.
- Манифест: `data/manifests/test-other.json`.
- NeMo: [7a9b3ff](https://github.com/NVIDIA-NeMo/Speech/tree/7a9b3ffd953fd47e2ed011c036776a2ea9556407).
- Checkpoint SHA256: `859fcd9d4d2e995b459f06e33fbf41d2feccc150029980f72bd0b9c7d41bca63`.
- Источники: [Fast Conformer (2023), Table 5](https://arxiv.org/abs/2305.05084) и [model card NVIDIA](https://huggingface.co/nvidia/stt_en_fastconformer_transducer_large).

`config.yaml` — сводка параметров оценки. `metrics.json`, [архитектура и SHA256](architecture.json), [restored config](restored_config.yaml), [decoding](decoding.yaml) и [run environment](environment.json) получены из артефактов job 4654848; SHA256 скрипта совпадает. HPC hostname удалён. Повторный запуск не проводился.

Для повторной оценки: поместить checkpoint по пути из `config.yaml`, подготовить манифест командой `python scripts/prepare_librispeech.py --data-root /path/to/LibriSpeech`; из корня проекта в GPU-окружении выполнить `python scripts/evaluate_asr.py`.
