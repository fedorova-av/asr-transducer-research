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

EXP-003 — промежуточная валидация от 26.12.2026, step 28428 (206 завершённых эпох): dev-clean WER 2.50%, dev-other WER 6.62%. Лучшие dev WER 2.40% (step 25944) и 6.45% (step 28014) соответственно. Последний resume-checkpoint — step 28463 (207-я эпоха); возобновление на 4 V100 в очереди. Test WER ещё не измерен. [Подробности](EXP-003_training_ls/).
