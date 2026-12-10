# SciAudit Student — MaLiNi

Проверка 18 утверждений по трём научным статьям: ручная разметка, однопроходная LLM
на полном тексте и агент с поиском и самопроверкой. Вердикты: `warranted`, `overclaimed`,
`contradicted`, `insufficient`.

## Данные

| ID | Статья | Разметка | Независимая проверка |
| --- | --- | --- | --- |
| P30 | [When High Accuracy Hides Poor Calibration](https://aclanthology.org/2026.acl-long.2128/) | Нияз | Лиля |
| P48 | [CLIMB: Class-imbalanced Learning Benchmark on Tabular Data](https://arxiv.org/abs/2505.17451) | Марина | Нияз |
| P49 | [SCORE: Systematic COnsistency and Robustness Evaluation for Large Language Models](https://aclanthology.org/2025.naacl-industry.39/) | Лиля | Марина |

По шесть утверждений на статью. Сохраняйте эти `paper_id`: от них зависят пути и ссылки `bid`.
PDF находятся в `data/raw/`, JSON и PNG — в `data/papers/`.
Библиография и карта источников — в `data/submission/paper_sources.jsonl`.

Для подготовки PDF из корня проекта:

```bash
python -m pip install -r requirements.txt
python scripts/pdf_to_json.py
python scripts/extract_figures.py
```

Первый скрипт пересоздаёт JSON, второй извлекает рисунки и добавляет ссылки.
Повторная конвертация может менять `bid`: после неё нужно перепроверить ссылки в разметке.
Формулы с проблемным извлечением сохраняются также изображениями. Схема проверяет формат,
а таблицы и формулы, используемые как доказательства, требуют сверки с PDF.

## Форматы

Все `.jsonl` — UTF-8, один объект на строку. Связь между файлами — по `instance_id`.

- `inputs.jsonl`: `instance_id`, `paper_id`, `article_path`, `claim`; без правильного ответа.
- `manual.jsonl`: независимый ответ человека, `supporting_eids`, объяснение и время работы.
- `reviews.jsonl`: проверка другим участником с реальным `reviewer_id` и замечаниями.
- `llm_raw.jsonl`, `agent_raw.jsonl`: исходные валидные ответы моделей, без ручного исправления.
- `llm_corrected.jsonl`, `agent_corrected.jsonl`: версии после проверки человеком.
- `final_annotations.jsonl`: итог после согласования и независимой проверки.

`supporting_eids` и `predicted_eids` содержат существующие `bid` блоков соответствующей статьи.
Схемы находятся в `schemas/`. Синтетические примеры `data/examples/` не являются результатами команды.

## Итоговый GPU-эксперимент

Оба метода используют `Qwen/Qwen3-4B-Instruct-2507`, ревизию
`cdbee75f17c01a7cc42f958dc650907174af0554`, A100 80 ГБ, FP16 без квантизации,
dynamic KV-cache, SDPA, greedy decoding, thinking выключен. Контекст — 131072, ответ — 512 токенов.
Baseline читает все текстовые блоки статьи, включая полный P48 (около 97700 входных токенов).
Prefill частями по 2048 сохраняет предыдущий контекст; статья не обрезается.
Это текстовый эксперимент: модель читает таблицы и подписи, но не PNG рисунков.

Агент выполняет BM25 по всем блокам → план дополнительных запросов → повторный поиск →
первоначальный вердикт → самопроверку. Поиск не использует ручные evidence и `source_location`.
Таблицы передаются целиком. JSON Schema constrained decoding одинаков для обоих методов;
после генерации отдельно проверяются формат и ссылки. Ошибки сохраняются в trace,
ответы не исправляются автоматически и не заменяются на `insufficient`.

| Метод | Валидные ответы | Совпадение с final_annotations | Macro-F1 (2 класса) | Evidence F1 |
| --- | ---: | ---: | ---: | ---: |
| Ручная исходная разметка | 18/18 | 17/18 (94,4%) | 0,818 | 0,947 |
| LLM, полный текст | 18/18 | 8/18 (44,4%) | 0,383 | 0,357 |
| Агент | 18/18 | 7/18 (38,9%) | 0,352 | 0,449 |

Итоговый набор: 16 `warranted`, два `overclaimed`; постоянный `warranted` даёт 88,9% accuracy.
Исходные manual-вердикты сохранены: для p30_04 итоговый overclaimed согласован со статусом resolved.
Старые показатели 9/18 и 8/18 относились к первоначальному manual, а не к итоговому набору. Обобщать результаты на другие
статьи и сбалансированные наборы нельзя. Агент лучше совпадает по ID evidence, но хуже
по вердиктам. Подробный разбор, самопроверка и устойчивость — в [отчёте](reports/report.md).

Старый Qwen3-8B прогон (12/18 валидных, BM25 для P48) — отдельный предварительный эксперимент.
Его прежние журналы `logs/baseline/` не используются как результаты нового полного baseline.
Перед заменой `llm_raw.jsonl` сохранён старый набор в `outputs/preliminary_qwen3_8b.jsonl`.

## Дополнительная проверка устойчивости и контроль

В [протоколе](data/robustness/README.md) описаны восемь утверждений и два варианта для
каждого: перефразирование и нейтральное изменение оформления статьи. Сохранены входы,
манифест и результаты проверки кандидатов BM25. Независимая сверка эквивалентности
участником ожидается. В `data/control/` зафиксированы входы и предварительный эталон P50.

По итоговому эталону micro precision/recall по evidence составили 26,1%/23,5% для LLM
и 42,9%/35,3% для агента. Сводка ошибок по классам и числа ручных исправлений
приведены в [отчёте](reports/report.md).

В GPU-прогоне совпали вердикты в 5/8 валидных пар с перефразированием и в 7/8 пар с форматированием. На P50 вердикты совпали с предварительным эталоном в 2/6 для LLM и 4/6 для агента. Метрики и журналы сохранены в `logs/followup/`.

## Запуск

Для воспроизведения полного контекста использовались Linux, Python 3.11 и A100 80 ГБ.
Фактические версии и контрольные суммы записаны в `logs/final/*/config.json`.
Готовый ноутбук — `notebooks/malini_full_agent.ipynb`.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run.py --method baseline --input data/submission/inputs.jsonl --output outputs/preflight.jsonl --log-dir logs/preflight --preflight --revision cdbee75f17c01a7cc42f958dc650907174af0554
python run.py --method baseline --input data/submission/inputs.jsonl --output outputs/new_llm.jsonl --log-dir logs/new_llm --revision cdbee75f17c01a7cc42f958dc650907174af0554
python run.py --method agent --input data/submission/inputs.jsonl --output outputs/new_agent.jsonl --log-dir logs/new_agent --revision cdbee75f17c01a7cc42f958dc650907174af0554
python run.py --method agent --reverse-blocks --input data/submission/inputs.jsonl --output outputs/new_reversed.jsonl --log-dir logs/new_reversed --revision cdbee75f17c01a7cc42f958dc650907174af0554
```

Непустые выходные файлы и папки логов не перезаписываются. Используйте новые пути для нового запуска.
Если полный контекст не помещается в лимит, программа завершает запуск с ошибкой, не обрезая статью.
Опции `--quantization nf4` и `--kv-cache quantized` предназначены для отдельного эксперимента
с экономией памяти; они не использовались в приведённых результатах.

```bash
python scripts/validate.py --kind prediction --path data/submission/llm_raw.jsonl
python scripts/validate.py --kind prediction --path data/submission/agent_raw.jsonl
python scripts/score.py --gold data/submission/final_annotations.jsonl --pred data/submission/llm_raw.jsonl --trace logs/final/llm_full/trace.jsonl
python scripts/score.py --gold data/submission/final_annotations.jsonl --pred data/submission/agent_raw.jsonl --trace logs/final/agent_raw/trace.jsonl
python scripts/compare_robustness.py --help
python scripts/check_submission.py --data-dir data/submission
```

Итоговая оценка использует `final_annotations.jsonl`; manual сохраняет исходный человеческий ответ.
`check_submission.py` сообщает о пустых файлах и незавершённых review; успешная схема не означает,
что все этапы проекта готовы. Снимок эталона и метрики текущего анализа — в `reports/results/`.
CPU-тесты проверяют пайплайн, а качество модели оценивается по реальным GPU-ответам.

## Что осталось перед сдачей

Код, raw-ответы, corrected/final разметка, комментарии review и расчёт метрик собраны.
Статусы и участники review оформлены по предоставленным командой согласованным записям;
исходные ответы моделей сохранены. Отчёт доступен в Markdown и PDF.
Перед публикацией выполните check_submission и проверьте фактический вклад участников.
Нужно завершить презентацию на 5 минут и до 23:59 10 декабря загрузить в Moodle ссылку
на репозиторий, отчёт и презентацию. Коммиты и отправку в Moodle выполняет команда.

Не добавляйте в Git пароли, токены, SSH-ключи, веса моделей и временные архивы.
