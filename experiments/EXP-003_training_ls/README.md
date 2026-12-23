# EXP-003 — Fast Conformer Transducer Large LS (from scratch)

Статус: обучение не завершено.

## Цель

Воспроизвести результат [Fast Conformer (2023), Table 4](https://arxiv.org/abs/2305.05084): WER 4.99% на LibriSpeech test-other при обучении с нуля.

## Конфигурация

[Базовый YAML NeMo](../../configs/fast-conformer_transducer_bpe.yaml) · [V100](full/v100/configs/training.yaml) · [A100](full/a100/configs/training.yaml)

| Параметр | Значение |
|---|---|
| Dataset | LibriSpeech 960h (281187 train-записей после фильтрации) |
| Encoder | Fast Conformer, 17 × 512, 8 heads, DW-striding ×8, kernel 9 |
| Prediction network / Joint | LSTM 640 (1 слой) / 640 |
| Loss | RNN-T, mean_batch |
| Tokenizer | SentencePiece Unigram, 1024 токена |
| Optimizer | AdamW |
| Scheduler | CosineAnnealing |
| Learning rate | 0.005 |
| Warmup steps | 15000 |
| Optimizer steps | 80000 |
| GPU | 2 × V100 / A100 |
| Precision | 16-mixed / bf16-mixed |
| Batch size | 16 |
| Gradient accumulation | 64 |
| Global batch size | 2048 (номинально) |
| Seed | 42 |
| Checkpoint averaging | Last 5 |

В статье использовались 32 GPU, в эксперименте — 2 GPU с DDP и накоплением градиентов.

[Статистика датасета](dataset_audit.json)

## Результаты

Промежуточные результаты V100 на 22.12.2026.

| Метрика | Значение |
|---|---:|
| Optimizer steps | 9400 / 80000 |
| Dev-clean WER, % ↓ (best) | 3.30 |
| Dev-other WER, % ↓ (best) | 8.82 |
| Peak GPU allocated, GiB | 13.85 |

![Training curves](figures/v100/4665073_r0/training.png)

![Performance curves](figures/v100/4665073_r0/performance.png)

Сопоставимый GPU benchmark и итоговая оценка на test-clean/test-other пока не проведены.

[Метрики](metrics.json) · [Скаляры TensorBoard](figures/v100/4665073_r0/scalars.csv) · [События обучения](training_events.jsonl)

## Воспроизведение

- [Зависимости](../../requirements/requirements.txt) · [Окружение](../../requirements/environment.json)
- [Конфиги benchmark](benchmark/)
- [Конфиги обучения](full/)
- [Скрипт обучения](../../scripts/train_full.py)
- [Slurm V100](../../slurm/full_v100.sbatch) · [Slurm A100](../../slurm/full_a100.sbatch)

Для нового запуска необходимы подготовленные манифесты и tokenizer. Исходная recipe tokenizer не сохранена. Slurm-шаблоны после переноса не проверялись повторным запуском.

Для resume используются оригинальная конфигурация HPC и исходный tokenizer.
