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
| EXP-003 | Обучение с нуля на 960h | — | — | — | — |
