# Реестр экспериментов

## AN4

| Серия | Test WER, % | Результаты |
|---|---:|---|
| [AN4 · абляции RNN-T](preliminary/AN4/) | 71,67 (Combined · beam 4) | [Ноутбук](preliminary/AN4/03_AN4_Results.ipynb) |

## LibriSpeech

| ID | Эксперимент | WER clean, % ↓ | WER other, % ↓ | RTF (test-other) ↓ | GPU·h |
|---|---|---:|---:|---:|---:|
| [EXP-001](EXP-001_baseline/) | Fast Conformer Transducer Large | — | 3,8018 | 0,001713 | — |
| [EXP-002](EXP-002_baseline_ls/) | Fast Conformer Transducer Large LS | — | 4,99016 | 0,001391 | — |
| [EXP-003](EXP-003_training_ls/) | Обучение с нуля на 960h | — | — | — | — |

EXP-003, снимок 22.12.2026 11:35 UTC: V100 — 9 400 / 80 000 шагов, dev-clean WER 3,326%, dev-other WER 8,819% (валидация на шаге 9 384). A100 в очереди. Это validation, не test.

[Графики и конфигурация EXP-003](EXP-003_training_ls/README.md)
