# AN4 — Предварительные эксперименты

Дата: 14–15.12.2026

Статус: завершено

## Цель

Проверить цикл обучения Fast Conformer RNN-T с нуля на малом корпусе и выбрать конфигурацию по минимальному validation WER. AN4 используется для диагностики и абляций, а не для сравнения LSTM и Transformer.

## Конфигурация

| Параметр | Baseline |
|---|---|
| Encoder | Fast Conformer, 17 × 512, 8 heads |
| Prediction network / Joint | LSTM 640 (1 слой) / 640 |
| Loss | RNN-T, mean_volume |
| Tokenizer | SentencePiece BPE-64 |
| Optimizer / LR | AdamW / 0.0005 |
| Batch size / epochs | 16 / 30 |
| Precision / seed | 16-mixed / 42 |
| GPU | Tesla T4 (Kaggle) |

| Split | Записи | Дикторы |
|---|---:|---:|
| Train | 849 | 66 |
| Validation | 99 | 8 |
| Test | 130 | 10 |

Пересечений дикторов нет. Проведены 12 обучающих вариантов и отдельная диагностика overfit на 12 train-записях. [Оригинальные конфигурации](configs/).

Combined: encoder 8 × 256 и LR 0.0001. Конфигурация и beam size выбраны на validation (WER 76.04% для greedy и 72.07% для beam 4).

## Результаты

| Вариант | Test WER, % ↓ | Test CER, % ↓ | RTF ↓ |
|---|---:|---:|---:|
| Baseline · greedy | 93.27 | 93.50 | 0.0031 |
| Combined · greedy | 76.20 | 71.75 | 0.0025 |
| Combined · beam 4 | 71.67 | 62.90 | 0.0719 |

| Ресурсы обучения | Baseline | Combined |
|---|---:|---:|
| Параметры, млн | 112.87 | 17.40 |
| Время, мин | 9.39 | 4.25 |
| Peak GPU allocated, GiB | 3.35 | 0.79 |

RTF: T4, FP32, batch ≤16, после прогрева; preprocessing + encoder + decoder, без WAV I/O и H2D.

[Полный анализ абляций, кривые обучения и ошибки](results.ipynb) · [Метрики](metrics.json).

## Вывод

Combined снижает test WER с 93.27% до 76.20% (greedy) и уменьшает объём модели и ресурсы обучения. Beam 4 дополнительно снижает WER до 71.67%, но увеличивает RTF. Overfit на 12 записях достиг WER 16.92% (10/12 точных).

Результаты получены на одном seed и малом корпусе; WER остаётся высоким. На новых текстах WER лучшего варианта составляет 77.43%, на текстах, встречавшихся в train, — 42.06%. Выводы нельзя переносить напрямую на LibriSpeech.

## Воспроизведение

- [Обучение и оценка](train.ipynb) — самодостаточный ноутбук, GPU + Internet в Kaggle. Сначала `MODE = "smoke"`, затем `"full"` для всей серии.
- [Анализ исторических результатов](results.ipynb) — CPU, не требует повторного обучения.
- [Конфиги](configs/) · [Окружение Kaggle](environment.json) · [Зависимости Kaggle](requirements.txt) · [Аудит](analysis_data.json).

```bash
# Для локального просмотра и выполнения results.ipynb
python -m pip install pandas matplotlib jupyter
jupyter lab
```

Исторические метрики из `rnnt_experiments_reports.zip` сохранены без изменений; 13 конфигураций соответствуют историческим SHA256 в Git. [Исходный тренировочный ноутбук](https://github.com/fedorova-av/asr-transducer-research/blob/f65f266/experiments/preliminary/AN4/02_RNNT_Experiments.ipynb) доступен в предыдущем коммите.

Новый `train.ipynb` выполняет обучение и оценку непосредственно в ячейках (без worker.py и автоматического resume), записывает результаты отдельно и использует jiwer для WER/CER с исключением пробелов в CER. После рефакторинга GPU-прогон не проводился; исторические цифры не являются результатами новой версии.
