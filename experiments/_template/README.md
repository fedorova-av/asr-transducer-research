# EXP-{NNN} · {Название}

**Автор:** {имя} · **Дата:** {ГГГГ-ММ-ДД} · **Статус:** {статус}

<!-- Добавить ссылки на Weeek, Git commit и TensorBoard, если доступны. -->

## 01 · Гипотеза и критерий успеха

{Гипотеза, метрика, порог успеха и ограничения.}

## 02 · Что изменилось

**Baseline:** {ID или исходная модель}.

- {Компонент}: {было} → {стало}.

## 03 · Requirements

- **Среда:** {Python, PyTorch, CUDA, NeMo, commit}.
- **Ресурсы:** {GPU, RAM/VRAM, дисковое пространство}.
- **Данные и артефакты:** {датасет, манифесты, tokenizer, checkpoint}.
- [requirements.txt](../../requirements/requirements.txt)

## 04 · Условия обучения и оценки

| Параметр | Значение |
|---|---|
| Архитектура | {encoder, predictor, joint, loss} |
| Инициализация | {checkpoint / с нуля, freeze} |
| Данные | {split, версии, нормализация} |
| Обучение | {GPU, precision, batch, steps, seed} |
| Оценка | {выбор checkpoint, decoder, beam, batch} |
| RTF | {GPU, precision, warmup, границы замера} |

## 05 · Результаты

**Run ID:** {ID и число запусков}

| Метрика | Baseline | Experiment | Δ |
|---|---:|---:|---:|
| WER ↓, % · {split} | — | — | — |
| CER ↓, % · {split} | — | — | — |
| RTF ↓ | — | — | — |
| Peak GPU, GiB ↓ | — | — | — |
| GPU·h ↓ | — | — | — |

<!-- Δ = experiment − baseline. Сопоставлять одинаковые условия; для повторов указывать mean ± std. -->

## 06 · Вывод и решение

- **Критерий:** {выполнен / нет / недостаточно данных}.
- **Результат:** {числа и ограничения}.
- **Далее:** {решение}.

## 07 · Воспроизведение

[config.yaml](config.yaml) · [metrics.json](metrics.json) · [requirements.txt](../../requirements/requirements.txt)

<details>
<summary>Команды запуска</summary>

```bash
# Train / eval
{команды}
```

</details>

<!-- Указать источники конфигов и метрик; отсутствующие параметры отметить явно. -->
