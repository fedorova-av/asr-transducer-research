# EXP-001 — Fast Conformer Transducer Large

Дата: 2026-12-18

Статус: test-other завершён; test-clean не оценён.

## Цель

Воспроизвести результат pretrained Fast Conformer Transducer Large на LibriSpeech test-other: 3.79% WER в [Fast Conformer (2023), Table 5](https://arxiv.org/abs/2305.05084).

Модель: [nvidia/stt_en_fastconformer_transducer_large](https://huggingface.co/nvidia/stt_en_fastconformer_transducer_large), обученная на NeMo ASRSET 3.0. Веса и архитектура не изменялись, обучение не проводилось.

## Конфигурация

[Базовый YAML NeMo](../../configs/fast-conformer_transducer_bpe.yaml) ([upstream commit 7a9b3ff](https://github.com/NVIDIA-NeMo/Speech/blob/7a9b3ffd953fd47e2ed011c036776a2ea9556407/examples/asr/conf/fastconformer/fast-conformer_transducer_bpe.yaml)).

| Параметр | Значение |
|---|---|
| Encoder | Fast Conformer, 17 × 512, 8 heads, DW-striding ×8, kernel 9 |
| Prediction network / Joint | LSTM 640 (1 слой) / 640 |
| Loss | RNN-T, mean_volume |
| Tokenizer | SentencePiece Unigram, 1024 токена |
| Parameters | 114.10 млн |
| Dataset | LibriSpeech test-other, 2939 записей |
| GPU | Tesla V100-SXM2-32GB |
| Decoding | greedy_batch, max_symbols=10 |
| Batch size / workers / seed | 16 / 4 / 42 |

Отличия сохранённой конфигурации checkpoint от базового YAML:

| Параметр | Base YAML | Checkpoint |
|---|---|---|
| `tokenizer.dir` | `???` | `/tokenizers/NeMo_ASR_SET/English/asr_set_3.0/tokenizer_spe_unigram_v1024` |
| `train_ds.batch_size` | 16 | 1 |
| `optim.lr` | 0.005 | 0.0025 |
| `optim.sched.min_lr` | 0.0005 | 1e-6 |

Это параметры сохранённого checkpoint, а не подтверждённые настройки исходного обучения NVIDIA или нашего инференса. [Restored config](restored_config.yaml).

## Результаты

| Метрика | Статья (Table 5) | EXP-001 |
|---|---:|---:|
| Test-other WER, % ↓ | 3.79 | 3.80 |
| Test-other CER, % ↓ | — | 1.47 |
| RTF ↓ | — | 0.001713 |
| Inference, s ↓ | — | 32.94 |
| Throughput, × realtime ↑ | — | 583.80 |
| Peak GPU allocated, GiB ↓ | — | 1.31 |
| Peak GPU reserved, GiB ↓ | — | 1.52 |

Нормализация: lowercase и collapse whitespace. RTF измерен на test-other синхронизированным `model.transcribe()` после прогрева, без загрузки модели.

## Вывод

WER 3.8018% отличается от Table 5 на +0.01185 п.п. и при округлении совпадает с [model card NVIDIA](https://huggingface.co/nvidia/stt_en_fastconformer_transducer_large) (3.80%). Test-clean не оценён. Следующий этап — EXP-002 (Large LS).

## Воспроизведение

- [Конфигурация оценки](config.yaml) · [Модель](restored_config.yaml) · [Декодирование](decoding.yaml)
- [Архитектура](architecture.json) · [Метрики](metrics.json) · [Окружение](environment.json)
- [Зависимости](../../requirements/requirements.txt) · [Slurm](../../slurm/exp001_baseline.sbatch)

```bash
python scripts/prepare_librispeech.py --data-root /path/to/LibriSpeech
python scripts/evaluate_asr.py
```
