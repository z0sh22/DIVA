# DIVA / SciAudit

DIVA проверяет научные утверждения по полному тексту статьи. Агент ищет до пяти блоков с помощью BM25, отдельно оценивает доказательства на этапе Verification и перепроверяет решение на этапе Self-check. Однопроходный baseline выносит вердикт по тексту статьи за один вызов модели. Ответы содержат один из четырёх вердиктов и ссылки на блоки `bid`.

- **Камиля Гибадуллина** — данные и Retrieval.
- **Даша Макеева** — LLM-baseline и Verification.
- **Ксения Карпеева** — Self-check и Robustness. [Вклад участников](reports/contributions.md)

## Данные и результаты

Набор включает HellaSwag-Pro, RFT Generalization и Alfarra et al., по шесть утверждений на статью. В `data/submission/` хранятся входы, метаданные публикаций, 18 сырых ответов baseline и 18 ответов DIVA. В `data/robustness/` находятся манифест и 16 предсказаний на преобразованных входах. Исходные и изменённые статьи используют одни и те же идентификаторы блоков. Корпус и черновая командная разметка восстанавливаются из предоставленного архива.

| Путь | Содержимое |
| --- | --- |
| `src/`, `schemas/` | Пайплайн, промпты и форматы данных |
| `data/papers/`, `data/submission/`, `data/robustness/` | Статьи, входы, разметка и предсказания |
| `scripts/`, `tests/` | Подготовка данных, валидация, расчёт метрик и тесты |
| `logs/`, `outputs/` | Архив сохранённых запусков и локальные результаты |
| `reports/` | Отчёт, аудит источников, метрики, графики и вклад участников |

Файлы сдачи в `data/submission/`:

| Обязательные JSONL | Содержимое |
| --- | --- |
| [paper_sources.jsonl](data/submission/paper_sources.jsonl), [inputs.jsonl](data/submission/inputs.jsonl) | Три источника и 18 утверждений |
| [manual.jsonl](data/submission/manual.jsonl), [reviews.jsonl](data/submission/reviews.jsonl), [final_annotations.jsonl](data/submission/final_annotations.jsonl) | Самостоятельная командная разметка, независимые проверки и итоговый эталон |
| [llm_raw.jsonl](data/submission/llm_raw.jsonl), [llm_corrected.jsonl](data/submission/llm_corrected.jsonl) | 18 исходных ответов Gemini Baseline и их проверка |
| [agent_raw.jsonl](data/submission/agent_raw.jsonl), [agent_corrected.jsonl](data/submission/agent_corrected.jsonl) | 18 исходных ответов DIVA и их проверка |

`human_minutes` содержит ретроспективные приблизительные оценки участниц по памяти. Источник разметки и разногласия описаны в [основном отчёте](reports/report.md).

### Итоговые результаты

| Метрика | Gemini Baseline | DIVA |
| --- | ---: | ---: |
| Accuracy вердиктов | 44,4% | 61,1% |
| Macro-F1 вердиктов | 0,292 | 0,212 |
| Evidence micro-F1 | 0,298 | 0,820 |
| Точное совпадение evidence | 2/18 | 11/18 |
| Исправленные вердикты | 10/18 | 7/18 |
| Приблизительное время проверки на claim | 11,36 мин | 7,44 мин |

Self-check улучшил 6 вердиктов, ухудшил 1 и в 3 случаях сменил один ошибочный класс на другой. Для 8 независимо подтверждённых перефразирований совпали 6/8 вердиктов и 5/8 наборов `bid`, accuracy изменилась с 5/8 до 7/8. Для форматирования совпали 7/8 вердиктов и 5/8 наборов `bid`, accuracy изменилась с 5/8 до 6/8. [Подробности robustness](reports/robustness_results.md).

## Установка

Команды выполняются из корня проекта в PowerShell. PyMuPDF нужен для восстановления строк HellaSwag-Pro по PDF, matplotlib — для построения графиков.

```powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install pymupdf matplotlib
```

В свежем клоне укажите путь к выданному команде архиву `DIVA_3_articles_18_claims_CODEX_READY (1).zip`. Импорт проверяет контрольные суммы и не заменяет конфликтующие данные. Если статьи уже импортированы и таблицы исправлены, начните с валидации.

```powershell
$dataset = 'ПУТЬ_К_АРХИВУ.zip'
python -m scripts.import_dataset "$dataset"
python -m scripts.repair_hellaswag_tables "$dataset"
python scripts/robustness.py prepare --inputs data/submission/inputs.jsonl --edits data/robustness/ai_prechecked_edits.jsonl --output data/robustness --provisional-ai
```

Последняя команда восстанавливает форматированные статьи из исходных блоков и сохраняет подтверждения в существующем манифесте.

## Проверка и пересчёт без API

Команды ниже используют сохранённые результаты. Распакуйте [архив журналов](logs/DIVA_final_evidence.zip) в отдельный каталог. В нём есть конфигурации, промежуточные стадии, попытки, токены и `SHA256.json`.

```powershell
python -m unittest discover -s tests -v
python scripts/validate.py --kind input --path data/submission/inputs.jsonl
python scripts/validate.py --kind prediction --path data/submission/llm_raw.jsonl --inputs data/submission/inputs.jsonl
python scripts/validate.py --kind prediction --path data/submission/agent_raw.jsonl --inputs data/submission/inputs.jsonl
python scripts/validate.py --kind prediction --path data/robustness/predictions.jsonl --inputs data/robustness/inputs.jsonl
python scripts/check_submission.py --data-dir data/submission
python -m zipfile -e logs/DIVA_final_evidence.zip outputs/restored
python -m scripts.final_analysis --main-run outputs/restored/outputs/experiments/2026-12-10-gemini --robustness-run outputs/restored/outputs/experiments/2026-12-10-gemini-robustness --output outputs/reproduced --final-annotations --plots
```

Файл `outputs/reproduced/final_annotations_metrics.json` воспроизводит [итоговые метрики](reports/results/final_annotations_metrics.json), включая матрицы ошибок, результаты по статьям, правки, Self-check и сравнение преобразований с исходными метками. `main_metrics.json` сохраняет предварительные сравнения с черновиком и AI-аудитом.

## Новый запуск с API

Создайте локальный `.env` на основе `.env.example` и укажите ключ. В сохранённых экспериментах использовалась `gemini-3.5-flash-lite` через Gemini Chat Completions. Эти команды отправляют новые запросы и записывают результаты отдельно от файлов сдачи.

```powershell
python run.py --method baseline --input data/submission/inputs.jsonl --output outputs/new-baseline.jsonl --log logs/new-baseline.log
python run.py --method agent --input data/submission/inputs.jsonl --output outputs/new-agent.jsonl --log logs/new-agent.log
```

## Отчёты

- [Основной отчёт](reports/report.md) — постановка, протокол, результаты и анализ ошибок.
- [Robustness](reports/robustness_results.md) — 16 предсказаний, стабильность вердиктов и `bid`, независимое подтверждение 8/8 перефразирований.
- [Отчёт DOCX](reports/DIVA_research_report.docx) и [презентация PPTX](reports/DIVA_defense.pptx).
- [Метрики и графики](reports/results/) и [материалы для защиты](reports/presentation_results.md).
- [Сверка с заданием](reports/final_requirements_audit.md), [аудит PDF](reports/pdf_audit.md) и [AI-аудит утверждений](reports/audit/DIVA_ai_audit_summary.md).
