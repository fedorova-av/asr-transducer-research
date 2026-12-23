# EXP-003 — Fast Conformer Transducer Large LS (from scratch)

Статус: обучение не завершено. Последний опубликованный снимок — 2026-12-22, 11:35 UTC (V100, шаг 9400).

## Цель

Воспроизвести результат [Fast Conformer (2023), Table 4](https://arxiv.org/abs/2305.05084): 4.99% WER на LibriSpeech test-other при обучении с нуля.

## Конфигурация

[Базовый YAML NeMo](../../configs/fast-conformer_transducer_bpe.yaml) · [V100](full/v100/configs/training.yaml) · [A100](full/a100/configs/training.yaml)

| Параметр | Значение |
|---|---|
| Encoder | Fast Conformer, 17 × 512, 8 heads, DW-striding ×8, kernel 9 |
| Prediction network / Joint | LSTM 640 (1 слой) / 640 |
| Loss | RNN-T, mean_batch |
| Tokenizer | SentencePiece Unigram, 1024 токена |
| Optimizer / scheduler | AdamW / CosineAnnealing |
| Peak LR / warmup | 0.005 / 15000 шагов |
| Optimizer steps | 80000 |
| GPU / strategy | 2 × V100 или A100 / DDP |
| Precision | V100: 16-mixed; A100: bf16-mixed |
| Batch size / accumulation | 16 / 64 |
| Global batch size | 2048 (номинально) |
| Seed | 42 |
| Checkpoint averaging | 5 последних весовых checkpoint, интервал 1000 шагов |

В статье использовались 32 GPU. Здесь global batch size = 16 × 2 × 64; на границах эпох возможны неполные batch.

## Данные

LibriSpeech 960h. Фильтрация train по длительности: 0.1–20 s.

| Split | Записи |
|---|---:|
| Train-960 | 281187 |
| Dev-clean | 2703 |
| Dev-other | 2864 |
| Test-clean | 2620 |
| Test-other | 2939 |

До фильтрации: 281241 train-запись (961.05 h); после — 281187 (960.71 h). Пересечений дикторов при аудите не обнаружено.

[Dataset audit](dataset_audit.json) · [Манифесты](manifests_summary.json)

## GPU benchmark

[Конфиг V100](benchmark/v100/configs/benchmark.yaml) · [Конфиг A100](benchmark/a100/configs/benchmark.yaml)

V100 benchmark (job 4654912) завершился ошибкой Numba signature mismatch; на момент снимка A100 не стартовала (job 4654913). Сопоставимых результатов GPU benchmark пока нет.

| Показатель V100 × 2 (full) | Значение |
|---|---:|
| Peak allocated, GiB/GPU | 13.85 |
| Median step, s (последние 100 измеренных обновлений) | 17.36 |
| Median step, s (последние 100 логированных полных шагов) | 33.48 |

Показатели времени рассчитаны по разным выборкам и не являются результатом сопоставимого GPU-бенчмарка.

![V100 performance curves](figures/v100/4665073_r0/performance.png)

## Результаты обучения

Промежуточный снимок V100, run `4665073_r0`.

| Метрика | Значение |
|---|---:|
| Optimizer steps | 9400 / 80000 (11.75%) |
| Accumulated loss, первый → последний logged step | 1308.90 → 29.65 |
| Dev-clean WER, % (latest / best) | 3.33 / 3.30 |
| Dev-other WER, % (latest / best) | 8.82 / 8.82 |
| Validation passes | 68 |
| Последний validation step | 9384 |
| Learning rate | 0.00313346 |

![V100 training curves](figures/v100/4665073_r0/training.png)

Графики — снимок TensorBoard на 22.12.2026. Validation WER переведён в проценты; validation loss не вычисляется (`compute_eval_loss: false`).

[Метрики](metrics.json) · [Скалярные значения TensorBoard](figures/v100/4665073_r0/scalars.csv) · [События обучения](training_events.jsonl)

## Вывод

На опубликованном снимке loss снизился, dev-clean WER достиг 3.30%, dev-other — 8.82%. Обучение, checkpoint averaging и оценка на test-clean/test-other ещё не завершены. Сравнение с Table 4 возможно после итоговой оценки.

## Воспроизведение

- [Зависимости](../../requirements/requirements.txt) · [Окружение](../../requirements/environment.json)
- [Скрипт обучения](../../scripts/train_full.py) · [Slurm V100](../../slurm/full_v100.sbatch) · [Slurm A100](../../slurm/full_a100.sbatch)

Для нового запуска: подготовить LibriSpeech и tokenizer `data/tokenizers/unigram_1024_ls`. Исходная recipe tokenizer не сохранена. Slurm-шаблоны после переноса не проверялись повторным запуском.

```bash
python scripts/prepare_librispeech.py --data-root /path/to/LibriSpeech
python scripts/prepare_librispeech_train.py --data-root /path/to/LibriSpeech

export NEMO_ENV=/path/to/nemo312
export CODEC_WORKSPACE=/path/to/new-workspace
mkdir -p "$CODEC_WORKSPACE" experiments/EXP-003_training_ls/full/v100/logs
sbatch slurm/full_v100.sbatch
```

Для resume действующего эксперимента использовать оригинальные HPC YAML и tokenizer, а не опубликованные YAML с изменёнными путями. SHA256 конфигураций сохранены в `metrics.json`.
