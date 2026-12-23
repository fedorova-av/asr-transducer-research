# EXP-003 · Fast Conformer Transducer Large LS, training from scratch

**Статус на 22.12.2026, 11:35 UTC:** V100 обучается; A100 в очереди (Priority). Результаты промежуточные.

## Цель и конфигурация

Воспроизвести результат [Fast Conformer (2023), Table 4](https://arxiv.org/abs/2305.05084): WER 4,99% на LibriSpeech test-other без pretrained weights.

| Параметр | Статья | EXP-003 |
|---|---|---|
| Train | LibriSpeech | 960h (281 187 записей после фильтра 0,1–20 s; 960,71 h) |
| Encoder | Fast Conformer Large | 17 × 512, 8 heads, DW-striding ×8, kernel 9 |
| Predictor / Joint | RNN-T | LSTM 1 × 640 / Joint 640 |
| Tokenizer | Unigram 1024 | Unigram 1024 |
| Optimizer / schedule | AdamW / cosine | AdamW / CosineAnnealing |
| Peak LR / warmup | 0,005 / 15 000 | 0,005 / 15 000 |
| Steps / global batch | 80 000 / 2048 | 80 000 / 2048 nominal |
| GPUs | 32 | 2, DDP |
| Checkpoint averaging | Last 5 | Сохранение 5 весовых checkpoint каждые 1000 шагов; averaging ещё не проведён |

[Конфиг V100](full/v100/configs/training.yaml) · [Конфиг A100](full/a100/configs/training.yaml). Номинальный global batch = 16 × 2 × 64; хвосты эпох могут содержать неполный batch. V100 использует `16-mixed`, A100 — `bf16-mixed`.

**Данные:** 281 241 train-запись до фильтрации (961,05 h), dev-clean 2 703, dev-other 2 864, test-clean 2 620, test-other 2 939. Пересечений дикторов и utterance ID при аудите не обнаружено. [Dataset audit](dataset_audit.json).

## GPU benchmark и текущий прогресс

| Показатель | V100 × 2 | A100 × 2 |
|---|---:|---:|
| Benchmark job | 4654912 (failed: Numba signature mismatch) | 4654913 (pending) |
| Full job | 4665073 (running) | 4654913 (pending; маршрутизирован на full запуск) |
| Optimizer steps | 9 400 / 80 000 (11,75%) | — |
| Peak allocated, GiB/GPU | 13,85 | — |
| Последняя оценка median step, s | 17,36 | — |
| Последние 100 логированных полных шагов, median s | 33,48 | — |
| Latest saved checkpoint step | 9 399 | — |

V100 работает, но сравнение GPU пока невозможно: первый 20-step benchmark не завершился, A100 не стартовала. На графике логированных шагов виден переход примерно от 21 к 33–34 s/step. Последние 100 измеренных обновлений в callback и последние 100 логированных полных шагов — разные выборки: логирование раз в 5 шагов может искажать оценку скорости. Оценка оставшихся 409 compute hours не гарантирует срок завершения. Выбор GPU после сопоставимого измерения.

## Обучение и валидация

| Метрика | Значение |
|---|---:|
| Accumulated loss, первый → последний logged step | 1308,90 → 29,65 |
| Dev-clean WER, latest (best) | 3,326% (3,298%) |
| Dev-other WER, latest (best) | 8,819% (8,819%) |
| Validation passes | 68 |
| Последний validation step | 9384 |
| Learning rate | 0,00313346 (warmup) |

![V100 training curves](figures/v100/4665073_r0/training.png)

![V100 performance curves](figures/v100/4665073_r0/performance.png)

Графики взяты из TensorBoard. Validation WER переведён из долей в проценты; TensorBoard step для validation отличается от `trainer.global_step` на 1. Loss убывает; среди сохранённых значений нет NaN/Inf. Периодические провалы accumulated loss требуют учёта неполных накоплений на границе эпох. Validation loss не логируется (`compute_eval_loss: false`). Test WER ещё не измерялся; вывод о воспроизведении Table 4 преждевременен.

[Скалярные значения TensorBoard](figures/v100/4665073_r0/scalars.csv) · [Метрики](metrics.json) · [События обучения](training_events.jsonl)

## Воспроизведение

[Requirements](../../requirements/requirements.txt) · [HPC environment](../../requirements/environment.json) · [Training script](../../scripts/train_full.py) · [V100 Slurm](../../slurm/full_v100.sbatch) · [A100 Slurm](../../slurm/full_a100.sbatch)

### Онлайн-мониторинг TensorBoard

При запуске обучения `TensorBoardLogger` записывает события в `$CODEC_WORKSPACE/tensorboard/EXP-003/full/<gpu>/<run_id>`. Для живого просмотра открой SSH-сессию с пробросом порта (пример для настроенного SSH-алиаса HPC), затем активируй окружение и запусти TensorBoard на узле, где разрешено его выполнение:

```bash
ssh -L 6006:127.0.0.1:6006 hse-cluster
# На HPC, в окружении nemo312:
tensorboard --logdir "$CODEC_WORKSPACE/tensorboard/EXP-003/full" --host 127.0.0.1 --port 6006
```

На компьютере открой `http://localhost:6006/`. Значение `CODEC_WORKSPACE` должно указывать на то же внешнее хранилище, что и при запуске обучения. При необходимости включи автоматическое обновление в TensorBoard. Закрытие панели не останавливает Slurm job. PNG в README — фиксированный снимок для отчётности, а не live dashboard. Если политика кластера запрещает TensorBoard на login node, требуется разрешённый интерактивный узел и соответствующий SSH-туннель.

Для нового запуска: подготовить LibriSpeech-манифесты (сначала `scripts/prepare_librispeech.py --data-root /path/to/LibriSpeech`, затем `scripts/prepare_librispeech_train.py --data-root /path/to/LibriSpeech`), tokenizer `data/tokenizers/unigram_1024_ls` и пустое внешнее хранилище. Точный скрипт обучения tokenizer в архиве отсутствует. Slurm-шаблоны адаптированы под корень репозитория и не проверялись повторным запуском.

```bash
# Только для нового запуска при готовых данных, не для активного job.
export NEMO_ENV=/path/to/nemo312
export CODEC_WORKSPACE=/path/to/new-workspace
export SBATCH_ACCOUNT=your-slurm-account
mkdir -p "$CODEC_WORKSPACE" experiments/EXP-003_training_ls/full/v100/logs
sbatch slurm/full_v100.sbatch
```

В опубликованных training YAML абсолютные пути заменены относительными. SHA256 исходного V100 YAML хранится в `metrics.json`: изменение конфигурации меняет digest, поэтому для resume уже запущенного HPC-эксперимента следует использовать оригинальный файл с кластера, а не опубликованный YAML.

Графики можно обновить из нового audit ZIP локально:

```bash
python -m pip install -r requirements/requirements-plot.txt
python scripts/plot_tensorboard.py /path/to/asr_repo_audit.zip --output experiments/EXP-003_training_ls/figures
```

Скрипт извлекает `simple_value` scalar events Lightning; разные run IDs остаются раздельными. Сырые event-файлы не нужны в Git. Окончательный test после checkpoint averaging ещё предстоит.
