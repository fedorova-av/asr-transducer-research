# ASR Transducer Research

Исследование архитектуры prediction network в Fast Conformer Transducer:
сравнение LSTM и Transformer в составе RNN-T по качеству распознавания
речи и вычислительной эффективности.

## Эксперименты

| ID | Описание |
|---|---|
| [AN4](experiments/preliminary/AN4/) | Sanity check и абляции RNN-T |
| [EXP-001](experiments/EXP-001_baseline/) | Оценка pretrained Fast Conformer Transducer Large |
| [EXP-002](experiments/EXP-002_baseline_ls/) | Оценка pretrained Fast Conformer Transducer Large LS |
| [EXP-003](experiments/EXP-003_training_ls/) | Обучение Fast Conformer Transducer с нуля на LibriSpeech 960h |

Метрики и конфигурации представлены в [реестре экспериментов](experiments/README.md).

## Структура репозитория

- `requirements/` — зависимости и окружение.
- `configs/` — конфигурации моделей и экспериментов.
- `scripts/` — подготовка данных, обучение и оценка моделей.
- `slurm/` — запуск экспериментов на HPC.
- `experiments/` — протоколы и результаты экспериментов.

## Файлы экспериментов

Основные артефакты (`experiments/EXP-*`, состав зависит от типа эксперимента):

- `README.md` — цель, конфигурация, результаты и выводы.
- `config.yaml` — параметры оценки модели.
- `restored_config.yaml` — конфигурация модели из checkpoint.
- `architecture.json` — компоненты модели, число параметров и SHA256.
- `decoding.yaml` — конфигурация декодирования.
- `environment.json` — окружение запуска.
- `metrics.json` — метрики и характеристики производительности.

Для EXP-003 (обучение):

- `benchmark/` — конфигурации GPU-бенчмарков.
- `full/` — конфигурации полного обучения.
- `dataset_audit.json` — статистика датасета и проверка пересечений.
- `manifests_summary.json` — пути, размеры, количество записей и SHA256 манифестов.
- `training_events.jsonl` — события обучения.
- `run_history.md` — история запусков, остановок и изменений runtime-конфигурации.
- `figures/` — графики обучения и производительности (`*.png`), скаляры TensorBoard (`scalars.csv`).

`preliminary/` — предварительные эксперименты в ноутбуках; `_template/` — шаблон нового эксперимента.

## Окружение

- Python 3.12.16
- PyTorch 2.11.0
- CUDA 12.6
- NeMo 3.1.0 (`7a9b3ff`)

```bash
pip install -r requirements/requirements.txt
```

[Зафиксированные зависимости](requirements/requirements-lock.txt) ·
[Окружение](requirements/environment.json)

## Источники

- [Fast Conformer (2023)](https://arxiv.org/abs/2305.05084)
- [Базовая конфигурация NeMo](configs/fast-conformer_transducer_bpe.yaml)
- [LibriSpeech](https://www.openslr.org/12)
