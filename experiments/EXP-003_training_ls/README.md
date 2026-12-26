# EXP-003 — Fast Conformer Transducer Large LS (from scratch)

Статус на 26.12.2026: обучение прервано на 2 V100, возобновление на 4 V100 поставлено в очередь (Slurm job `4699878`).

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
| GPU | 2 × V100 до остановки; 4 × V100 для resume |
| Precision | 16-mixed / bf16-mixed |
| Batch size | 16 |
| Gradient accumulation | 64 → 32 при переходе на 4 GPU |
| Global batch size | 2048 (номинально) |
| Seed | 42 |
| Checkpoint averaging | Last 5 |

В статье использовались 32 GPU, в эксперименте — DDP и накопление градиентов с global batch size 2048. Исходный YAML сохранён для resume; фактические параметры нового запуска переопределяются в `train_full.py`.

[Статистика датасета](dataset_audit.json) · [Манифесты и их расположение](#манифесты)

## Результаты

Промежуточные результаты V100 на 26.12.2026 (job `4680012`, 2 × V100 32 GB).

| Метрика | Значение |
|---|---:|
| Last logged optimizer step | 28495 / 80000 |
| Last resume checkpoint | 28463 / 80000 |
| Completed epochs | 206 |
| Current epoch (checkpoint) | 207 |
| Optimizer steps per epoch (observed, 2 V100) | 138 |
| Approximate target epochs | 580 |
| Last validation step | 28428 |
| Dev-clean WER, % ↓ | 2.50 |
| Dev-other WER, % ↓ | 6.62 |
| Best dev-clean WER, % ↓ | 2.40 (step 25944) |
| Best dev-other WER, % ↓ | 6.45 (step 28014) |
| Accumulated loss (last logged step) | 23.68 |
| Mean step duration (last 100 full-batch updates), s | 17.60 |
| Effective throughput (last 100 full-batch updates), samples/s | 116.34 |
| Peak GPU allocated per rank, GiB | 13.86 |

206 полных эпох подтверждены значением `epoch=206` в checkpoint (нумерация с нуля). Последняя регулярная валидация — step 28428; checkpoint сохранён через 35 обновлений 207-й эпохи, последний logged step — через 67. Цель задана в optimizer steps, поэтому число запланированных эпох приблизительное.

WER указан по dev split; лучшие значения получены на разных шагах, не обязательно соответствуют сохранённым checkpoint. Результаты нового запуска на 4 GPU и test split ещё не получены.

### Графики

История до последнего logged step 28495. Вертикальная пунктирная линия (step 9534) отмечает resume и изменение частоты логирования; сплошная линия `Before optimization (log every 5)` соответствует run `4665073_r0`, пунктирная `After optimization (log every 100)` — run `4680012_r0`.

![Training curves](figures/v100/training.png)

![Performance curves](figures/v100/performance.png)

| Performance на 2 V100 | До оптимизации логирования | После оптимизации |
|---|---:|---:|
| `log_every_n_steps` | 5 | 100 |
| Последний estimate step | 9500 | 28450 |
| Mean step duration (100 full-batch updates), s | 20.61 | 17.60 |
| Median step duration (100 full-batch updates), s | 17.35 | 17.43 |
| Effective throughput, samples/s | 99.37 | 116.34 |

График производительности построен по скользящим окнам из 100 фактически измеренных полных optimizer steps, включая шаги с greedy WER decoding. Среднее время восстановлено из событий `estimate`: `remaining_compute_hours × 3600 / (80000 − step)`. Throughput — `2048 / mean_step_seconds`. Неполные окна в начале запуска исключены. Среднее время шага снизилось на 14.6%, effective throughput вырос на 17.1% (1.17×). Это сравнение стадий обучения, а не контролируемый GPU benchmark или end-to-end wall-clock throughput.

Скрипт регистрировал отдельные события `step` преимущественно через каждые 5 обновлений. При исходном `log_every_n_steps=5` эта выборка совпадала с дорогостоящим вычислением training WER и завышала оценку среднего времени. После resume на шаге 9534 логирование WER выполняется через 100 шагов; сравнение по всем обновлениям исключает это смещение выборки. Исходные скаляры сохранены для диагностики.

Сопоставимый GPU benchmark и итоговая оценка на test-clean/test-other пока не проведены.

[Метрики](metrics.json) · [События обучения](training_events.jsonl) · [Run 4665073_r0](figures/v100/4665073_r0/) · [Run 4680012_r0](figures/v100/4680012_r0/)

Графики воспроизводятся из HPC-архива `EXP003_20261226.zip` (JSONL и TensorBoard):

```bash
python scripts/plot_tensorboard.py /path/to/EXP003_20261226.zip \
  --output experiments/EXP-003_training_ls/figures \
  --history experiments/EXP-003_training_ls/training_events.jsonl
```

## Возобновление обучения

Job `4680012` завершился с `RuntimeError: Non-finite training loss`. Последний resume-checkpoint `step_00028463.ckpt` проверен: веса, состояния оптимизатора и SHA256 исходной конфигурации корректны. Точная первопричина NaN/Inf не установлена.

| Параметр | До 26.12 | Resume 26.12 |
|---|---:|---:|
| V100 / DDP ranks | 2 | 4 |
| Gradient accumulation | 64 | 32 |
| Effective batch size | 2048 | 2048 |
| RNN-T loss precision | Автоматическая | FP32 |
| Fused batch size | 16 | 8 |
| Gradient clipping (norm) | 0 | 1.0 |
| Resume checkpoint interval | 15 min | 5 min |
| Slurm time limit | 30 days | 20 days |

Добавлены проверка loss на каждом микробатче (после backward), диагностика DDP rank и длин последовательностей, до двух повторных попыток при численной ошибке. A100 benchmark `4654913` отменён. [История запусков и изменений](run_history.md).

## Манифесты

Манифесты JSONL находятся на HPC в `~/codec-ssl/data/manifests/` и не включаются в Git из-за размера и локальных путей к аудио. Ниже указаны пути относительно этой директории.

| Split | Manifest | Records |
|---|---|---:|
| Train | `train-960.json` | 281241 (281187 после фильтрации) |
| Dev-clean | `dev-clean.json` | 2703 |
| Dev-other | `dev-other.json` | 2864 |
| Test-clean | `test-clean.json` | 2620 |
| Test-other | `test-other.json` | 2939 |

[Сводка манифестов](manifests_summary.json) содержит относительные пути, число записей и размеры по аудиту, а также SHA256 всех девяти файлов, полученные на HPC 26.12.2026.

[Подготовка train](../../scripts/prepare_librispeech_train.py) · [Подготовка dev/test](../../scripts/prepare_librispeech.py)

## Воспроизведение

- [Зависимости](../../requirements/requirements.txt) · [Окружение](../../requirements/environment.json)
- [Конфиги benchmark](benchmark/)
- [Конфиги обучения](full/)
- [Скрипт обучения](../../scripts/train_full.py)
- [Slurm V100](../../slurm/full_v100.sbatch) · [Slurm A100](../../slurm/full_a100.sbatch)

Для нового запуска необходимы подготовленные манифесты и tokenizer. Исходная recipe tokenizer не сохранена. Конфигурация resume на 4 V100 поставлена в очередь, но фактическое обучение по ней ещё не началось.

Для resume используются оригинальная конфигурация HPC и исходный tokenizer.
