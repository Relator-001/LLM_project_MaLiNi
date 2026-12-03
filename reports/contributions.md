# Вклад участников

## Марина

### Ручная разметка, статья CLIMB (P48)

6 утверждений `p48_01`–`p48_06` из `inputs_marina_49.jsonl` (`data/papers/P48.json`).
Для каждого утверждения найдены блоки-доказательства (`supporting_eids` — `bid` статьи: абзацы,
подписи, таблицы), вынесен вердикт, записано обоснование со ссылками на разделы, таблицы и числа:

- `p48_01` — AUPRC по Random Undersampling против базового дерева в группе IR < 5 (табл. 2);
- `p48_02` — macro-F1 у SMOTEBagging и SMOTEBoost в группе экстремального дисбаланса (табл. 2);
- `p48_03` — зависимость вывода о Balanced Random Forest от выбора метрики (RQ3, табл. 2);
- `p48_04` — время обучения SVM-SMOTE в сравнении с ансамблями на деревьях (RQ5, рис. 3);
- `p48_05` — устойчивость Instance Hardness Threshold при росте дисбаланса (RQ6, рис. 4);
- `p48_06` — результаты гибридных методов SMOTEENN и SMOTETomek (прил. C.1, табл. 5).

Значения таблиц сверены с оригиналом (`data/raw/P48.pdf`): в табл. 2 числа приведены в ×10⁻²,
поэтому 0,494 и 0,510 соответствуют 49,4 и 51,0 и т. д.

### Исправление нумерации утверждений

Идентификаторы в локальных входных файлах были сдвинуты относительно объединённого
`data/submission/inputs.jsonl`: `inputs_marina_49.jsonl` использовал `p49_*` для статьи CLIMB
(а `p49_*` в репозитории заняты статьёй SCORE), а `inputs_lilya_50.jsonl` — `p50_*` для статьи
SCORE, при том что `data/papers/P50.json` не существует. В локальных файлах исправлены
`instance_id`, `paper_id` и `article_path` (тексты утверждений не изменялись), чтобы один
`instance_id` однозначно соответствовал одному утверждению во всех файлах проекта.

## Лиля

### Ручная разметка, статья SCORE (P49)

6 утверждений `p49_01`–`p49_06` из `inputs_lilya_50.jsonl` (`data/papers/P49.json`):

- `p49_01` — выброс-промпт за пределами межквартильного размаха на MMLU-Pro и AGIEval (§4.1, рис. 3);
- `p49_02` — средняя micro-accuracy на MATH у двух моделей Mistral (§4.1, табл. 4);
- `p49_03` — разброс accuracy при перестановке вариантов ответа (§4.2, табл. 5);
- `p49_04` — consistency rate при non-greedy-инференсе (§4.3, табл. 6);
- `p49_05` — агрегированные диапазоны accuracy после исключения выбросов (§4.4, табл. 7);
- `p49_06` — оговорка о непокрытых творческих задачах (§6).

Значения сверены с оригиналом (`data/raw/P49.pdf`).

## Нияз

### Ручная разметка, статья P30

6 утверждений `p30_01`–`p30_06` по статье «When High Accuracy Hides Poor Calibration…»
(см. `data/submission/manual.jsonl`).

---

## Общая проверка данных

- Все 12 записей проходят `schemas/student_annotation.schema.json`.
- Каждый `bid` в `supporting_eids` существует в `data/papers/<paper_id>.json` своей статьи.
- `instance_id` уникальны и совпадают с `data/submission/inputs.jsonl`.
- Распределение вердиктов по 12 новым записям: `warranted` — 12, `overclaimed` — 0,
  `contradicted` — 0, `insufficient` — 0.

## Соответствие нумерации статей

| список статей курса | paper_id в репозитории | статья | набор утверждений |
|---|---|---|---|
| № 49 | `P48` | CLIMB: Class-imbalanced Learning Benchmark on Tabular Data | `p48_*` |
| № 50 | `P49` | SCORE: Systematic COnsistency and Robustness Evaluation for LLMs | `p49_*` |
| — | `P30` | When High Accuracy Hides Poor Calibration… | `p30_*` |

Идентификатор префикса обязан совпадать с именем файла статьи (`data/papers/<paper_id>.json`),
поэтому ссылки на доказательства ведут на `P48.json` (CLIMB) и `P49.json` (SCORE).

## Что дальше

- Независимая проверка чужих утверждений: `data/submission/reviews.jsonl` (проверяет не автор
  утверждения) и согласованные записи — `data/submission/final_annotations.jsonl`.
- Пока это не сделано, статус новых записей — `draft`, `reviewer_id: null`.
