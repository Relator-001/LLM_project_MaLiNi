# SciAudit Student — проверка утверждений в научных статьях

В репозитории есть схемы и синтетические примеры для проверки утверждений, а также два скрипта для подготовки статей из PDF.

## Задача

Для каждого научного утверждения (`claim`) получить **полный текст статьи** и самостоятельно найти подтверждающие, ограничивающие или опровергающие фрагменты (`evidence`). Затем определить один из вердиктов `warranted`, `overclaimed`, `contradicted`, `insufficient`, обосновать его и сохранить ответ в JSONL.

Сравните независимую ручную разметку, **один вызов обычной LLM** и ваш **многошаговый агент**. Для ответов LLM и агента сохраняйте неизменённую и исправленную человеком версии. Итоговую разметку независимым образом проверяет другой студент. Отдельно исследуйте устойчивость агента при смыслосохраняющих изменениях входа.

## Подготовка статей

Используйте Python 3.12. Из корня репозитория выполните:

```powershell
python -m pip install -r requirements.txt
python scripts/pdf_to_json.py
python scripts/extract_figures.py
```

`pdf_to_json.py` читает PDF из `data/raw/` и создаёт JSON в `data/papers/`. В JSON сохраняются текст, таблицы, подписи, номера страниц и идентификаторы блоков `bid`. Если часть формулы не извлекается как текст, скрипт сохраняет фрагмент страницы в PNG и добавляет ссылку на него.

`extract_figures.py` сохраняет рисунки в `data/papers/<ID>_assets/` и добавляет к подписям относительные ссылки на PNG. При повторном запуске сначала пересоздайте JSON, затем добавьте ссылки на рисунки. Для трёх статей проекта получается три JSON, 18 рисунков и 5 фрагментов с формулами (23 PNG). Проверка схемы гарантирует формат JSON. Таблицы и формулы, на которых основаны вердикты, сверяйте с исходными PDF.

## Источники статей

| paper_id | № в списке статей | Статья | Авторы и год |
| --- | --- | --- | --- |
| P30 | — | [When High Accuracy Hides Poor Calibration: Rethinking Confidence Evaluation in Transformer-Based Text Classification with Balanced Brier Score](https://aclanthology.org/2026.acl-long.2128/) | Guilherme Fonseca, Gabriel Prenassi, Washington Cunha, Leonardo Rocha, Marcos André Gonçalves (2026) |
| P48 | 49 | [CLIMB: Class-imbalanced Learning Benchmark on Tabular Data](https://arxiv.org/abs/2505.17451) | Zhining Liu, Zihao Li, Ze Yang, Tianxin Wei, Jian Kang, Yada Zhu, Hendrik Hamann, Jingrui He, Hanghang Tong (2025) |
| P49 | 50 | [SCORE: Systematic COnsistency and Robustness Evaluation for Large Language Models](https://aclanthology.org/2025.naacl-industry.39/) | Grigor Nalbandyan, Rima Shahbazyan, Evelina Bakhturina (2025) |

PDF опубликованы Association for Computational Linguistics и MIT (NeurIPS 2025 Datasets and Benchmarks) по лицензии [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). JSON и PNG в `data/papers/` получены автоматической конвертацией текста, таблиц и отдельных фрагментов этих PDF.

Статья «Flaw or Artifact? Rethinking Prompt Sensitivity in Evaluating LLMs» в подготовку не входит: для неё нет ни PDF, ни JSON в этом репозитории, поэтому она не используется в `data/submission/`.

Полные библиографические данные (название, авторы, год, версия, ссылка на публикацию, локальные PDF/JSON) и карта `bid` → место в статье (`section`, страница, номер таблицы/рисунка) лежат в `data/submission/paper_sources.jsonl`.

## Нумерация статей и утверждений

Внутренние `paper_id` в репозитории и номера статей в списке курса — разные шкалы. Все данные проекта используют внутренние `paper_id`, потому что от них зависят имена файлов `data/papers/<paper_id>.json` и, следовательно, ссылки `bid` на доказательства:

| № в списке статей | paper_id | статья | префикс instance_id | набор утверждений |
| --- | --- | --- | --- | --- |
| 49 | `P48` | CLIMB | `p48_*` | `inputs_marina_49.jsonl` |
| 50 | `P49` | SCORE | `p49_*` | `inputs_lilya_50.jsonl` |
| — | `P30` | When High Accuracy Hides Poor Calibration… | `p30_*` | — |

Префикс `instance_id` всегда совпадает с `paper_id`: `p48_01` → `data/papers/P48.json`, `p49_01` → `data/papers/P49.json`. Поэтому в статье `P49` номер 50 из списка курса, а в статье `P48` — номер 49.

## Что заполнять

- `src/paper_loader.py` — загрузка статьи, представленной полным набором текстовых и табличных блоков.
- `src/retrieval.py` — самостоятельный поиск релевантных блоков статьи, **без готового evidence на входе**.
- `src/baseline.py` — один вызов LLM с полной статьёй и `claim`.
- `src/agent.py` — отдельные этапы retrieval → verdict → self-check с сохранением промежуточных результатов.
- `src/validation.py` — контроль формата данных и существования ссылок на блоки `bid`.
- `run.py` — единый CLI-запуск baseline/agent.
- `scripts/validate.py`, `scripts/check_submission.py`, `scripts/score.py` — проверка данных, комплектности и метрик.
- `reports/report.md`, `reports/contributions.md` — исследовательский отчёт и личный вклад участников.
- `tests/` — собственные тесты команды.

Этот список описывает этапы проекта после подготовки статей.

## Формат данных

- `schemas/paper.schema.json`: статья в JSON с упорядоченными `blocks` и уникальными внутри статьи `bid`.
- `schemas/claim_input.schema.json`: JSONL-вход `instance_id`, `paper_id`, `article_path`, `claim`. Во входе **нет** правильной метки или предварительно найденного evidence.
- `schemas/prediction.schema.json`: результат `verdict`, `confidence`, `predicted_eids`, `issue_tags`, `rationale_short`. **`predicted_eids` содержит `bid` блоков статьи** — это сохранённое для единообразия название поля, не отдельный набор `eid`.
- `schemas/student_annotation.schema.json`: разметка человека, исправления и согласованная версия (`supporting_eids` также содержит `bid`).
- `schemas/review.schema.json`: независимая проверка другим участником.

Формат `.jsonl`: один JSON-объект в одной строке, UTF-8. Все строки, относящиеся к одному утверждению, имеют один `instance_id`. `article_path` указывает на путь от корня проекта. Готовые статьи находятся в `data/papers/`. Материалы для сдачи сохраняйте в `data/submission/`. Не копируйте синтетические примеры как реальные результаты.

В `data/examples/` лежат синтетические (вымышленные) данные: статья, вход, ручная разметка, ответы моделей, их исправления, финальная разметка и иллюстрация проверки устойчивости.

## Контракт запуска проверки утверждений

```bash
python run.py --method baseline --input data/submission/inputs.jsonl --output data/submission/llm_raw.jsonl
python run.py --method agent --input data/submission/inputs.jsonl --output data/submission/agent_raw.jsonl
python scripts/validate.py --kind input --path data/submission/inputs.jsonl
python scripts/check_submission.py --data-dir data/submission
python scripts/score.py --gold data/submission/final_annotations.jsonl --pred data/submission/agent_raw.jsonl
```

Эти команды **не будут работать до написания соответствующего Python-кода**.

Не коммитьте API-ключи, секреты и полные тексты статей без права на распространение.
