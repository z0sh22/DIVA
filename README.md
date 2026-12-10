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

## Проверка и пересчёт без API

Команды ниже используют сохранённые результаты. Распакуйте [архив журналов](logs/DIVA_final_evidence.zip) в отдельный каталог. В нём есть конфигурации, промежуточные стадии, попытки, токены и `SHA256.json`.

```powershell
python -m unittest discover -s tests -v
python scripts/validate.py --kind input --path data/submission/inputs.jsonl
python scripts/validate.py --kind prediction --path data/submission/llm_raw.jsonl --inputs data/submission/inputs.jsonl
python scripts/validate.py --kind prediction --path data/submission/agent_raw.jsonl --inputs data/submission/inputs.jsonl
python scripts/validate.py --kind prediction --path data/robustness/predictions.jsonl --inputs data/robustness/inputs.jsonl
python scripts/check_submission.py --data-dir data/submission --allow-incomplete
python -m zipfile -e logs/DIVA_final_evidence.zip outputs/restored
python -m scripts.final_analysis --main-run outputs/restored/outputs/experiments/2026-12-10-gemini --robustness-run outputs/restored/outputs/experiments/2026-12-10-gemini-robustness --output outputs/reproduced --plots
```

Пять человеческих JSONL остаются пустыми до независимой проверки и фактических исправлений. После заполнения [форм](data/review_templates/README.md) запустите `python scripts/check_submission.py --data-dir data/submission` без флага `--allow-incomplete`.

## Новый запуск с API

Создайте локальный `.env` на основе `.env.example` и укажите ключ. В сохранённых экспериментах использовалась `gemini-3.5-flash-lite` через Gemini Chat Completions. Эти команды отправляют новые запросы и записывают результаты отдельно от файлов сдачи.

```powershell
python run.py --method baseline --input data/submission/inputs.jsonl --output outputs/new-baseline.jsonl --log logs/new-baseline.log
python run.py --method agent --input data/submission/inputs.jsonl --output outputs/new-agent.jsonl --log logs/new-agent.log
```

## Отчёты

- [Основной отчёт](reports/report.md) — постановка, протокол, результаты и анализ ошибок.
- [Robustness](reports/robustness_results.md) — 16 реальных прогонов, стабильность вердиктов и `bid`. Семантическое подтверждение другим участником остаётся открытым.
- [Метрики и графики](reports/results/) и [материалы для защиты](reports/presentation_results.md).
- [Сверка с заданием](reports/final_requirements_audit.md), [аудит PDF](reports/pdf_audit.md) и [AI-аудит утверждений](reports/audit/DIVA_ai_audit_summary.md).
