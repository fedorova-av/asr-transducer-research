# Результаты экспериментов

## Preliminary

| Эксперимент | Dataset | Decoding | Test WER, % ↓ |
|---|---|---|---:|
| [AN4](preliminary/AN4/) | AN4 | Beam search (4) | 71.67 |

## LibriSpeech

| Эксперимент | Модель | WER clean, % ↓ | WER other, % ↓ | CER other, % ↓ | RTF other ↓ |
|---|---|---:|---:|---:|---:|
| [EXP-001](EXP-001_baseline/) | Fast Conformer Large | — | 3.80 | 1.47 | 0.001713 |
| [EXP-002](EXP-002_baseline_ls/) | Fast Conformer Large LS | — | 4.99 | 2.10 | 0.001391 |
| [EXP-003](EXP-003_training_ls/) | Fast Conformer Large LS (from scratch) | — | — | — | — |

RTF для EXP-001 и EXP-002 получен по первоначальному протоколу оценки.
