# DIVA / SciAudit — проверка научных утверждений

Сравниваем независимую ручную разметку, однопроходный LLM-baseline и агента DIVA с этапами BM25 Retrieval → Verification → Self-check.

## Задача

Для каждого научного утверждения (`claim`) получить **полный текст статьи** и самостоятельно найти подтверждающие, ограничивающие или опровергающие фрагменты (`evidence`). Затем определить один из вердиктов `warranted`, `overclaimed`, `contradicted`, `insufficient`, обосновать его и сохранить ответ в JSONL.

Сравните независимую ручную разметку, **один вызов обычной LLM** и ваш **многошаговый агент**. Для ответов LLM и агента сохраняйте неизменённую и исправленную человеком версии. Итоговую разметку независимым образом проверяет другой студент. Отдельно исследуйте устойчивость агента при смыслосохраняющих изменениях входа.

## Структура проекта

- `src/paper_loader.py` — загрузка статьи, представленной полным набором текстовых и табличных блоков.
- `src/retrieval.py` — самостоятельный поиск релевантных блоков статьи, **без готового evidence на входе**.
- `src/baseline.py` — один вызов LLM с полной статьёй и `claim`.
- `src/agent.py` — отдельные этапы retrieval → verdict → self-check с сохранением промежуточных результатов.
- `src/self_check.py` — независимая перепроверка по полной статье, реализованная Ксенией Карпеевой.
- `src/validation.py` — контроль формата данных и существования ссылок на блоки `bid`.
- `run.py` — единый CLI-запуск baseline/agent.
- `scripts/validate.py`, `scripts/check_submission.py`, `scripts/score.py` — проверка данных, комплектности и метрик.
- `requirements.txt` — зависимости ваших реализаций.
- `reports/final_report.md`, `reports/pdf_audit.md`, `reports/submission_checklist.md`, `reports/contributions.md` — отчёт, аудит источников, статус сдачи и вклад участников.
- `tests/` — собственные тесты команды.

## Формат данных

- `schemas/paper.schema.json`: статья в JSON с упорядоченными `blocks` и уникальными внутри статьи `bid`.
- `schemas/claim_input.schema.json`: JSONL-вход `instance_id`, `paper_id`, `article_path`, `claim`. Во входе **нет** правильной метки или предварительно найденного evidence.
- `schemas/prediction.schema.json`: результат `verdict`, `confidence`, `predicted_eids`, `issue_tags`, `rationale_short`. **`predicted_eids` содержит `bid` блоков статьи** — это сохранённое для единообразия название поля, не отдельный набор `eid`.
- `schemas/student_annotation.schema.json`: разметка человека, исправления и согласованная версия (`supporting_eids` также содержит `bid`).
- `schemas/review.schema.json`: независимая проверка другим участником.

Формат `.jsonl`: один JSON-объект в одной строке, UTF-8. Все строки, относящиеся к одному утверждению, имеют один `instance_id`. `article_path` указывает на путь от корня проекта. Для реальных статей заполните `data/papers/`, а материалы для сдачи — `data/submission/`. Не копируйте синтетические примеры как реальные результаты.

`data/examples/` содержит синтетический пример. Исследовательский набор включает HellaSwag-Pro, RFT Generalization и Alfarra et al. и по шесть claims на статью. Локальная папка `reference/` содержит исходную черновую таблицу и бланки ревизии. Для агента и baseline используйте только `data/submission/inputs.jsonl` и указанные в нём статьи.

## Установка и импорт данных

Выполните из корня проекта в PowerShell:

```powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install pymupdf matplotlib
python -m scripts.import_dataset "ПУТЬ_К_АРХИВУ.zip"
python -m scripts.repair_hellaswag_tables "ПУТЬ_К_АРХИВУ.zip"
python scripts/validate.py --kind input --path data/submission/inputs.jsonl
python -m unittest discover -s tests -v
```

PyMuPDF нужен для корректировки табличных строк HellaSwag-Pro, matplotlib для отчётных графиков. Импорт сверяет контрольные суммы архива и останавливается при конфликтующей версии статьи или claim. После корректировки таблиц используйте существующие JSON и сверяйте их версию по `papers_sha256` в каталоге запуска.

Создайте локальный `.env` на основе `.env.example`, если файла ещё нет. Вставьте ключ Gemini только в `.env`. В локальном эксперименте использовался совместимый Chat Completions endpoint Google и `gemini-3.5-flash-lite`.

## Поиск по статье

Установите зависимости командой `python -m pip install -r requirements.txt` и выполните из корня проекта:

```bash
python -m src.retrieval data/examples/SYNTH_P01.json "accuracy" --top-k 5
python -m unittest discover -s tests
```

`retrieve(claim, blocks, top_k=5)` возвращает словарь с полями `claim` и `evidence`. В `evidence` сохраняются исходные `bid`, `text` и `page` (если страница в статье отсутствует, `page` равен `null`). BM25 оценивает совпадения слов и чисел в тексте, названиях разделов и подписях блоков.

Если у вас есть исходный `Retrieval.ipynb`, выгрузите подготовленные Камилей блоки в локальные `outputs/HSP.json` и `outputs/RFT.json`:

```bash
python -m scripts.export_retrieval_papers path/to/Retrieval.ipynb
```

Экспорт сохраняет идентификаторы, порядок, текст и страницы. Для блоков RFT без информации о типе используется `kind: "other"`. Рисунки и сложные таблицы следует сверять с оригинальным PDF. Подготовленные тексты и ноутбук хранятся локально.

## Проверка и подготовка материалов

```bash
python -m pip install -r requirements.txt
python scripts/validate.py --kind input --path data/submission/inputs.jsonl
python scripts/check_submission.py --data-dir data/submission --allow-incomplete
python scripts/validate.py --kind prediction --path outputs/experiments/2026-12-10-gemini/llm_raw.jsonl --inputs data/submission/inputs.jsonl
python scripts/validate.py --kind prediction --path outputs/experiments/2026-12-10-gemini/agent_raw.jsonl --inputs data/submission/inputs.jsonl
```

Baseline и агент готовы к запуску с настроенной моделью и заполненным входным файлом. Для отчёта о доле и времени человеческих исправлений передайте `--baseline-corrected` или `--agent-corrected` в `scripts/score.py`.

## Запуск LLM-baseline

Установите зависимости из `requirements.txt`. Для подключения модели нужен API Chat Completions с поддержкой `response_format: {"type": "json_object"}`. Настройки можно задать в локальном `.env` в корне проекта. Переменные процесса имеют приоритет.

| Переменная | Значение |
| --- | --- |
| `SCIAUDIT_MODEL` | Идентификатор модели у поставщика API. |
| `SCIAUDIT_API_KEY` | Ключ API. Если переменная отсутствует, используется `OPENAI_API_KEY`. |
| `SCIAUDIT_BASE_URL` | Базовый URL API до `/chat/completions`. По умолчанию используется `OPENAI_BASE_URL` или `https://api.openai.com/v1`. |
| `SCIAUDIT_TIMEOUT`, `SCIAUDIT_RETRIES` | Таймаут в секундах и число повторов при временных ошибках. По умолчанию 60 и 2. |
| `SCIAUDIT_TEMPERATURE`, `SCIAUDIT_MAX_COMPLETION_TOKENS` | Необязательные параметры генерации. Если их пропустить, действуют настройки модели. |
| `SCIAUDIT_CONTEXT_BYTES` | Максимальный размер пользовательского JSON-сообщения baseline в байтах UTF-8. По умолчанию 48 000. Подберите лимит под контекст модели с учётом системного промпта и ответа. |
| `SCIAUDIT_MAX_PROMPT_BYTES` | Общий предел для системного и пользовательского сообщений в байтах UTF-8. Для Gemini по умолчанию 524 288 байт. При превышении запрос останавливается локально с указанием этапа и размера. |
| `SCIAUDIT_INPUT_USD_PER_MILLION`, `SCIAUDIT_OUTPUT_USD_PER_MILLION` | Необязательные тарифы для приблизительной оценки затрат по токенам из ответа API. |

```bash
python run.py --method baseline --input data/submission/inputs.jsonl --output outputs/llm_raw.jsonl
python -m unittest discover -s tests -v
```

Каждая строка входа содержит уникальный `instance_id`, `paper_id`, путь `article_path` от корня проекта и объект `claim` с полем `text`. Статья загружается по схеме `paper.schema.json`. Baseline передаёт модели полный текст, если он помещается в лимит. При превышении лимита он набирает целые блоки из разных частей статьи, деля её интервалы пополам, и отправляет выбранные блоки в исходном порядке. В журнал записываются `bid`, доля включённых блоков и доля текста по числу символов.

Один успешный ответ модели даёт одну строку по `prediction.schema.json`. `predicted_eids` проверяются по блокам, доступным модели. Временная ошибка HTTP или соединения вызывает повтор запроса. Некорректный ответ модели останавливает запуск с ошибкой. Выходной файл заменяется после успешной обработки всех строк. Журнал `logs/run.log` (или путь из `--log`) содержит параметры запросов, попытки, сведения о токенах и оценку стоимости при заданных тарифах.

## Подключение Verification к агенту

`src.agent.verify(instance_id, claim, evidence, *, article_metadata=None)` принимает текст утверждения и найденные блоки с `bid`, `text`, `page`. Опциональные метаданные содержат `paper_id` и `title`. Результат включает `claim`, использованные блоки `evidence`, `verdict`, `rationale`, `confidence` и `issue_tags`. При пустой выдаче Retrieval возвращается `insufficient` с пояснением и нулевой уверенностью. Ошибки API и формата ответа сообщаются отдельно.

Пример вызова из Python с синтетической статьёй и настроенной моделью:

```python
from src.agent import verify
from src.paper_loader import load_paper
from src.retrieval import retrieve

paper = load_paper("data/examples/SYNTH_P01.json")
retrieved = retrieve("Method Z achieves 82.0% accuracy on Dataset A.", paper["blocks"])
print(verify("demo_01", **retrieved))
```

`run.py --method agent` подключает `src.self_check.self_check`. Verification получает до пяти блоков от Retrieval. Self-check получает результат Verification и полную статью и возвращает итоговую запись по `prediction.schema.json`. В журнале сохраняются найденные `bid`, решение Verification, итоговый вердикт Self-check и размер промпта каждого LLM-вызова. Все промпты находятся в `src/prompts.py`.

Автоматические проверки используют синтетические статьи и имитацию ответов API. Реальный запуск на данных для сдачи требует заполненного `data/submission/inputs.jsonl` и доступа к модели.

## Пилот, продолжение и анализ

Используйте новую папку для новой конфигурации. Это реальные запросы, поэтому запускайте последовательно и проверьте квоту. Повтор команды с тем же каталогом пропускает готовые claims и успешно сохранённые стадии.

```powershell
python -m scripts.experiment --run-dir outputs/experiments/my-run --claim hellaswag_pro_v1_01
python -m scripts.experiment --run-dir outputs/experiments/my-run --all
python -m scripts.summarize_experiment --run-dir outputs/experiments/my-run --draft reference/table_annotations_DRAFT_NOT_GOLD.jsonl --output outputs/experiments/my-run/analysis --plots
```

Запуск сохраняет исходные ответы в `llm_raw.jsonl` и `agent_raw.jsonl`, промежуточные стадии в `stages/`, параметры и хеши в `configuration.json`, время и статус в `claims.jsonl`, вызовы и токены в `calls.jsonl`, поиск и сообщения модели в `pipeline.log`. `analysis/` содержит `summary.json`, `cases.csv`, источники графиков `plot_data.csv` и PNG/SVG. Draft agreement считается только по полностью парному набору с валидными предсказаниями. Оценка evidence доступна после независимой проверки `bid`.

Когда проверенная разметка готова, запустите:

```powershell
python scripts/validate.py --kind annotation --path data/submission/final_annotations.jsonl --inputs data/submission/inputs.jsonl
python scripts/score.py --gold data/submission/final_annotations.jsonl --baseline outputs/experiments/2026-12-10-gemini/llm_raw.jsonl --agent outputs/experiments/2026-12-10-gemini/agent_raw.jsonl --output outputs/metrics.json
```

## Robustness и офлайн-проверка сдачи

Получены 16 реальных вариантных предсказаний на восьми claims. Перефразирования предварительно проверены AI. Манифест сохраняет явные признаки отсутствия человеческого подтверждения. Проверку формата и подсчёт стабильности можно воспроизвести без повторных вызовов.

```powershell
python scripts/robustness.py prepare --inputs data/submission/inputs.jsonl --edits data/robustness/ai_prechecked_edits.jsonl --output data/robustness --provisional-ai
python scripts/validate.py --kind input --path data/robustness/inputs.jsonl
python scripts/validate.py --kind prediction --path data/robustness/predictions.jsonl --inputs data/robustness/inputs.jsonl
python -m scripts.final_analysis --main-run outputs/experiments/2026-12-10-gemini --robustness-run outputs/experiments/2026-12-10-gemini-robustness --output reports/results --plots
python -m unittest discover -s tests -v
```

Для продолжения существующего эксперимента используйте команду ниже с тем же каталогом и настройками. Она пропускает готовые прогнозы и успешные стадии. В новом каталоге или при отсутствующих результатах команда обращается к API.

```powershell
python -m scripts.run_robustness --main-run outputs/experiments/2026-12-10-gemini --inputs data/robustness --run-dir outputs/experiments/2026-12-10-gemini-robustness
```

После подтверждения эквивалентности тем же текстам отдельным участником, копию манифеста можно использовать для оценки accuracy. Сохраните её отдельно от манифеста прогона и укажите фактические `checked_by`. Команда также требует проверенную `final_annotations.jsonl`.

```powershell
python scripts/robustness.py score --original data/submission/agent_raw.jsonl --variants data/robustness/predictions.jsonl --gold data/submission/final_annotations.jsonl --manifest data/robustness/manifest_human_confirmed.jsonl --output outputs/robustness_gold_metrics.json
```

Отдельное неслепое сравнение с ChatGPT можно проверить через `python -m scripts.check_chatgpt_comparison --archive-dir ПУТЬ_К_ТРИО_АРХИВОВ --output reports/results/chatgpt_comparison.json`.

Материалы: [отчёт](reports/final_report.md), [устойчивость](reports/robustness_results.md), [данные для слайдов](reports/presentation_results.md), [аудит задания](reports/final_requirements_audit.md), [формы человеческой проверки](data/review_templates/README.md) и [чек-лист сдачи](reports/submission_checklist.md). [README Ксении](README_part3.md) сохраняет описание её реализации и исходного протокола.

Не коммитьте API-ключи, секреты и полные тексты статей без права на распространение.
