# Формы для человеческих этапов

Пять CSV предназначены для участников. В них 18 исходных `instance_id`. Записи с заполненными результатами добавляются в соответствующий `data/submission/*.jsonl` согласно схемам. Поля `paper_id`, `claim`, `article_path` и `raw_*` служат контекстом формы и не входят в схемы аннотаций. `supporting_eids`, `suggested_eids` и `changes_from_raw` оформляются как JSON-массивы, логические поля как `true`/`false`, `human_minutes` как число фактически измеренных минут. Пустое время не преобразуется в 0.

| Форма | JSONL | Действие человека |
| --- | --- | --- |
| `manual.csv` | `manual.jsonl` | Автор утверждения записывает собственные вердикт, `bid`, обоснование, идентификатор и время. `changes_from_raw` для ручной записи — `[]`. |
| `reviews.csv` | `reviews.jsonl` | Другой участник самостоятельно читает claim и PDF, проверяет источник и записывает решение и замечания. |
| `llm_corrected.csv` | `llm_corrected.jsonl` | Сверить исходный baseline, записать итоговый вердикт, evidence, причину изменений и фактическое время. |
| `agent_corrected.csv` | `agent_corrected.jsonl` | Сверить исходный DIVA тем же способом. |
| `final.csv` | `final_annotations.jsonl` | Обсудить разногласия, указать второго участника и статус `agreed` или `resolved` после согласования. |

Начинайте ручную и независимую проверку с PDF и claim до открытия файлов с модельными ответами. Для статей с разными версиями PDF сверяйте физическую страницу и текущий `bid`. Автоматизированный аудит может подсказать спорные места после самостоятельной работы. Источник черновика — командный снимок из входного ZIP. Он не содержит измеренных минут и имён независимых проверяющих. Исходные модельные JSONL используются только для заполнения `raw_*` и сохраняются без изменений.

```powershell
python -m scripts.prepare_human_forms
python scripts/validate.py --kind annotation --path data/submission/manual.jsonl --inputs data/submission/inputs.jsonl
python scripts/validate.py --kind review --path data/submission/reviews.jsonl --inputs data/submission/inputs.jsonl
python scripts/check_submission.py --data-dir data/submission
```
