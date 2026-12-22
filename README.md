# ASR Transducer Research

Исследование Fast Conformer Transducer: воспроизведение RNN-T baseline на LibriSpeech, затем сравнение LSTM и Transformer prediction network при сопоставимых условиях обучения и декодирования.

| Серия | Назначение | Статус |
|---|---|---|
| [AN4](experiments/preliminary/AN4/) | Sanity check и абляции RNN-T | Завершено |
| [EXP-001](experiments/EXP-001_baseline/) | Pretrained Large, Table 5 | Test-other оценён |
| [EXP-002](experiments/EXP-002_baseline_ls/) | Pretrained Large LS, Table 4 | Test-other оценён |
| [EXP-003](experiments/EXP-003_training_ls/) | Обучение с нуля на LibriSpeech 960h | V100 обучается; A100 ожидает |

[Реестр результатов](experiments/README.md) · [Шаблон экспериментов](experiments/_template/README.md) · [Fast Conformer (2023)](https://arxiv.org/abs/2305.05084)

## Воспроизведение

- HPC: Linux x86_64, Python 3.12.16, CUDA 12.6, PyTorch 2.11.0+cu126, NeMo `3.1.0+7a9b3ff`.
- [Основные зависимости](requirements.txt) · [Снимок зависимостей](requirements-lock.txt) · [Окружение](environment.json).
- [Базовый YAML NeMo](configs/fast-conformer_transducer_bpe.yaml) — снимок для commit `7a9b3ff`.
- Код запуска: `scripts/`, Slurm-шаблоны: `slurm/`.

```bash
python -m pip install -r requirements.txt
# Для повторения зафиксированного HPC-окружения:
python -m pip install -r requirements-lock.txt
```

Снимок окружения от 22.12.2026 прошёл `pip check` на HPC. Установка в чистой среде не проверена; локальная Anaconda-ссылка на pip исключена, editable NeMo заменён на ссылку с зафиксированным commit. AN4 использует отдельные зависимости Kaggle. Веса, аудио и сырые TensorBoard events не хранятся в Git.
