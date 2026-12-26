# EXP-003 — История запусков

## 22.12.2026 — оптимизация логирования

- Run `4665073_r0` приостановлен на шаге 9534: [графики и скаляры](figures/v100/4665073_r0/). Dev-clean WER 3.28%, dev-other WER 9.10%.
- `log_every_n_steps`: 5 → 100 (runtime override), чтобы реже выполнять greedy WER decoding при gradient accumulation.
- Возобновление полного обучения на 2 × V100 без изменения effective batch size.

## 26.12.2026 — остановка и подготовка resume

### Job 4680012 (2 × V100)

- Статус Slurm: `FAILED`, exit code `1:0`, elapsed `3-21:53:19`.
- Причина: `RuntimeError: Non-finite training loss` в `Control.on_train_batch_end` после проверки накопленного loss; сообщения Slurm о недоступности сервера мониторинга не являются непосредственной причиной исключения.
- Последний logged step: 28495; последний resume checkpoint: 28463; предыдущий: 28412. Последняя валидация выполнена на шаге 28428: dev-clean WER 2.50%, dev-other WER 6.62%.
- Лучшие dev WER в полной истории: clean 2.40% (step 25944), other 6.45% (step 28014), не один checkpoint. [Полная история обучения](figures/v100/training.png) · [Производительность](figures/v100/performance.png).
- После resume на step 9534 `log_every_n_steps` увеличен с 5 до 100. Сравнение по последним полным окнам из 100 фактически измеренных optimizer steps (`estimate`, steps 9500 и 28450): mean 20.61 → 17.60 с (−14.6%), effective throughput 99.37 → 116.34 samples/s (+17.1%). Стадии обучения различаются; это не контролируемый benchmark.
- Сравнение медиан выборки отдельных logged steps (33.48 → 17.38 с) переоценивает эффект, поскольку старая выборка совпадала с шагами вычисления training WER. Графики производительности перестроены по mean всех полных обновлений; исходные скаляры сохранены.
- Проверка `step_00028463.ckpt` на CPU: все floating-point tensors в `state_dict` и `optimizer_states` конечны; `global_step=28463`, `epoch=206`, AMP scale 32768. SHA256 checkpoint и исходного YAML совпадает.
- Точная причина NaN/Inf неизвестна: FP16 — возможный источник численной нестабильности; наличие сбоя после стабильных логов loss не доказывает конкретный источник.

### Job 4699878 (4 × V100) — PENDING

- A100 benchmark job `4654913` отменён; новый job подан в `rocky` и ожидает по `Priority`.
- Запрошены 4 V100 на одном узле. Time limit уменьшен с 30 до 20 суток без удаления задания. Прогноз `squeue --start` на момент проверки: `2026-12-28T00:22:20` (время кластера, изменяемый прогноз).
- Resume с шага 28463; target 80000. Число GPU 2 → 4, accumulation 64 → 32, batch size per GPU 16, effective batch size 2048; seed и LR schedule неизменны. Порядок выборок DDP после изменения world size может отличаться.
- FP16 mixed сохраняется для модели; RNN-T loss принудительно вычисляется в FP32 через `RNNTLoss._force_float32`. `fused_batch_size=8` вместо 16, gradient clipping norm 1.0 вместо 0. Исходный YAML и его SHA256 не меняются; параметры переопределяются в runtime и логируются.
- Resume checkpoint каждые 5 минут вместо 15. При нечисловом loss на микробатче логируются rank, step, batch index, длины аудио и таргетов; проверка происходит **после backward**, до сохранения checkpoint. Slurm-обёртка имеет максимум две повторные попытки (маркер `NONFINITE.json`); прочие ошибки не перезапускаются автоматически. Повторные попытки получают отдельный run ID.
- Изменения не гарантируют устранение причины NaN/Inf или отсутствие OOM. Новая конфигурация пока не проверена на GPU; нужны подтверждение resume, измерение throughput и проверка отсутствия повторных сбоев.
- Экспортированы оба потока JSONL и скаляры TensorBoard; в сводке манифестов зафиксированы SHA256 девяти файлов, полученные на HPC 26.12.2026.

Артефакты: [метрики](metrics.json), [скрипт обучения](../../scripts/train_full.py), [Slurm V100](../../slurm/full_v100.sbatch), [исходный YAML](full/v100/configs/training.yaml), [манифесты](manifests_summary.json).
