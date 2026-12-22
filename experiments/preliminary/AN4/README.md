# AN4 · Предварительные эксперименты

**Дата:** 2026-12-14–15 · **Статус:** завершено.

## 01 · Гипотеза и критерий успеха

Проверить цикл обучения RNN-T на AN4; выбрать конфигурацию по минимальному validation WER (CER, RTF — при равенстве).

## 02 · Что изменилось

13 обучающих запусков с нуля (LSTM, RNN-T loss), включая диагностику. Абляции: encoder, predictor, joint, tokenizer, SpecAugment, LR, reduction, epochs, decoding. Combined: encoder 8 × 256 и LR 0,0001.

Первый запуск 14.12: validation WER 92,07% (epoch 8), 95,86% (epoch 30); test не проводился. Таблицы ниже — серия 15.12.

## 03 · Requirements

- Kaggle: 1 × Tesla T4, Python 3.13.16, CUDA 13.0, PyTorch 2.11.0+cu130, NeMo 3.1.0+7a9b3ff.
- AN4: WAV, 16 кГц, mono; токенизаторы обучены на train.
- [requirements.txt](requirements.txt) · [environment.json](environment.json).

## 04 · Условия обучения и оценки

| Split | Записи | Дикторы | Аудио, мин |
|---|---:|---:|---:|
| Train | 849 | 66 | 37,98 |
| Validation | 99 | 8 | 4,46 |
| Test | 130 | 10 | 5,95 |

- Split по дикторам без пересечений, seed 42.
- Baseline: encoder 17 × 512 (8 heads), LSTM 640 (1 слой), Joint 640, BPE-64, AdamW, LR 0,0005, warmup 150, cosine, batch 16, 30 epochs, 16-mixed.
- Checkpoint и декодер — по validation. RTF: T4, FP32, batch ≤16, после прогрева; preprocessing + encoder + decoder, без WAV I/O и H2D. VRAM — peak allocated на обучении.

## 05 · Результаты

**Validation: 12 обучающих вариантов, greedy**

| Run | Вариант | Best epoch | WER, % | CER, % | Мин | GiB |
|---|---|---:|---:|---:|---:|---:|
| [12_combined](configs/12_combined.yaml) | Combined | 30 | 76.04 | 70.52 | 4.25 | 0.79 |
| [10_lower_lr](configs/10_lower_lr.yaml) | LR 0,0001 | 24 | 83.78 | 79.10 | 7.93 | 3.35 |
| [02_small_encoder](configs/02_small_encoder.yaml) | Encoder 8 × 256 | 23 | 89.55 | 86.64 | 4.27 | 0.79 |
| [01_baseline](configs/01_baseline.yaml) | Baseline | 17 | 90.81 | 90.22 | 9.39 | 3.35 |
| [09_reduction_mean](configs/09_reduction_mean.yaml) | Reduction mean | 20 | 91.17 | 90.82 | 7.64 | 3.35 |
| [04_bpe128](configs/04_bpe128.yaml) | BPE-128 | 20 | 91.53 | 91.27 | 7.65 | 3.34 |
| [03_light_aug](configs/03_light_aug.yaml) | Light SpecAugment | 17 | 91.71 | 90.60 | 7.54 | 3.35 |
| [08_unigram32](configs/08_unigram32.yaml) | Unigram-32 | 23 | 92.25 | 94.40 | 7.97 | 3.41 |
| [11_longer](configs/11_longer.yaml) | 100 эпох | 20 | 92.79 | 100.52 | 25.35 | 3.36 |
| [07_small_joint](configs/07_small_joint.yaml) | Joint 256 | 19 | 93.15 | 93.36 | 7.49 | 3.31 |
| [05_no_aug](configs/05_no_aug.yaml) | Без SpecAugment | 12 | 93.51 | 95.30 | 7.66 | 3.35 |
| [06_small_decoder](configs/06_small_decoder.yaml) | LSTM 256 | 23 | 95.50 | 96.57 | 7.51 | 3.29 |

[`00_overfit`](configs/00_overfit.yaml): 12 train-записей, WER 16,92% (шаг 125), 10/12 точных. Диагностика, вне сравнения.

**Декодирование Combined на validation**

| Декодер | WER, % | CER, % | RTF |
|---|---:|---:|---:|
| D01 · Greedy 10 | 76.04 | 70.52 | 0.0021 |
| D02 · Greedy 5 | 76.04 | 70.52 | 0.0022 |
| D03 · Beam 2 | 73.87 | 64.18 | 0.0273 |
| D04 · Beam 4 | 72.07 | 65.30 | 0.0610 |
| D05 · Beam 8 | 74.05 | 68.66 | 0.1577 |

**Финальная оценка на test (130 записей)**

| Вариант | WER, % | CER, % | RTF | Пустые | Точные |
|---|---:|---:|---:|---:|---:|
| Baseline · greedy | 93.27 | 93.50 | 0.0031 | 21 | 0/130 |
| Combined · greedy | 76.20 | 71.75 | 0.0025 | 0 | 10/130 |
| Combined · beam 4 | 71.67 | 62.90 | 0.0719 | 0 | 12/130 |

## 06 · Вывод и решение

- Test WER: 93,27% → 76,20% (Combined, −17,08 п. п.) → 71,67% (beam 4, ещё −4,53 п. п.).
- Combined: 112,87 → 17,40 млн параметров; 9,39 → 4,25 мин; 3,35 → 0,79 GiB.
- Один seed, высокий WER. На LibriSpeech результаты не переносить напрямую; LSTM/Transformer ещё не сравнены.

## 07 · Воспроизведение

[Результаты (выполненный ноутбук)](03_AN4_Results.ipynb) · [Обучение](02_RNNT_Experiments.ipynb) · [Конфиги](configs/) · [metrics.json](metrics.json) · [environment.json](environment.json)

Kaggle: GPU + Internet, `MODE = "full"`, Run All. Исходный архив: `rnnt_experiments_reports.zip`; конфиги сохранены без изменений (13/13 SHA256). Ноутбук результатов выполнен на CPU по архивным метрикам; тренировочный ноутбук после переноса не запускался. Веса, аудио и логи не включены.
