# EXP-002 — Fast Conformer Transducer Large LS

Дата: 2026-12-18

Статус: test-other завершён; test-clean не оценён.

## Цель

Воспроизвести результат pretrained Fast Conformer Transducer Large LS на LibriSpeech test-other: 4.99% WER в [Fast Conformer (2023), Table 4](https://arxiv.org/abs/2305.05084).

Модель: [stt_en_fastconformer_transducer_large_ls](https://catalog.ngc.nvidia.com/orgs/nvidia/nemo/models/stt_en_fastconformer_transducer_large_ls/1.0.0), обученная на LibriSpeech. Веса и архитектура не изменялись, обучение не проводилось.

## Конфигурация

[Базовый YAML NeMo](../../configs/fast-conformer_transducer_bpe.yaml) ([upstream commit 7a9b3ff](https://github.com/NVIDIA-NeMo/Speech/blob/7a9b3ffd953fd47e2ed011c036776a2ea9556407/examples/asr/conf/fastconformer/fast-conformer_transducer_bpe.yaml)).

| Параметр | Значение |
|---|---|
| Encoder | Fast Conformer, 17 × 512, 8 heads, DW-striding ×8, kernel 9 |
| Prediction network / Joint | LSTM 640 (1 слой) / 640 |
| Loss | RNN-T, mean_batch |
| Tokenizer | SentencePiece Unigram, 1024 токена |
| Parameters | 114.10 млн |
| Dataset | LibriSpeech test-other, 2939 записей |
| GPU | Tesla V100-SXM2-32GB |
| Decoding | greedy_batch, max_symbols=10 |
| Batch size / workers / seed | 16 / 4 / 42 |

Отличия сохранённой конфигурации checkpoint от базового YAML:

| Параметр | Base YAML | Checkpoint |
|---|---|---|
| `tokenizer.dir` | `???` | `/ws/tokenizers/convergence/tokenizer_spe_unigram_v1024` |
| `train_ds.batch_size` | 16 | 32 |
| `rnnt_reduction` | `mean_volume` | `mean_batch` |

Это параметры сохранённого checkpoint, а не подтверждённые настройки исходного обучения NVIDIA или нашего инференса. [Restored config](restored_config.yaml).

## Результаты

| Метрика | Статья (Table 4) | EXP-002 |
|---|---:|---:|
| Test-other WER, % ↓ | 4.99 | 4.99 |
| Test-other CER, % ↓ | — | 2.10 |
| RTF ↓ | — | 0.001391 |
| Inference, s ↓ | — | 26.74 |
| Throughput, × realtime ↑ | — | 719.02 |
| Peak GPU allocated, GiB ↓ | — | 1.31 |
| Peak GPU reserved, GiB ↓ | — | 1.52 |

Нормализация: lowercase и collapse whitespace. RTF измерен на test-other синхронизированным `model.transcribe()` после прогрева, без загрузки модели.

## Вывод

WER 4.99016% при округлении совпадает с Table 4. По сравнению с EXP-001 WER выше на 1.19 п.п.; модели обучены на разных корпусах. Test-clean не оценён. Следующий этап — EXP-003 (обучение с нуля).

## Воспроизведение

- [Конфигурация оценки](config.yaml) · [Модель](restored_config.yaml) · [Декодирование](decoding.yaml)
- [Архитектура](architecture.json) · [Метрики](metrics.json) · [Окружение](environment.json)
- [Зависимости](../../requirements/requirements.txt) · [Slurm](../../slurm/exp002_baseline_ls.sbatch)

```bash
python scripts/prepare_librispeech.py --data-root /path/to/LibriSpeech
python scripts/evaluate_asr_ls.py
```
