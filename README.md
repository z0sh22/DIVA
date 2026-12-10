# SciAudit Student — шаблон для разметки научных статей

Репозиторий содержит JSON-схемы, синтетические примеры, поиск по статье, LLM-baseline и этап Verification.

## Задача

Для каждого научного утверждения (`claim`) получить **полный текст статьи** и самостоятельно найти подтверждающие, ограничивающие или опровергающие фрагменты (`evidence`). Затем определить один из вердиктов `warranted`, `overclaimed`, `contradicted`, `insufficient`, обосновать его и сохранить ответ в JSONL.

Сравните независимую ручную разметку, **один вызов обычной LLM** и ваш **многошаговый агент**. Для ответов LLM и агента сохраняйте неизменённую и исправленную человеком версии. Итоговую разметку независимым образом проверяет другой студент. Отдельно исследуйте устойчивость агента при смыслосохраняющих изменениях входа.

## Что заполнять

- `src/paper_loader.py` — загрузка статьи, представленной полным набором текстовых и табличных блоков.
- `src/retrieval.py` — самостоятельный поиск релевантных блоков статьи, **без готового evidence на входе**.
- `src/baseline.py` — один вызов LLM с полной статьёй и `claim`.
- `src/agent.py` — отдельные этапы retrieval → verdict → self-check с сохранением промежуточных результатов.
- `src/validation.py` — контроль формата данных и существования ссылок на блоки `bid`.
- `run.py` — единый CLI-запуск baseline/agent.
- `scripts/validate.py`, `scripts/check_submission.py`, `scripts/score.py` — проверка данных, комплектности и метрик.
- `requirements.txt` — зависимости ваших реализаций.
- `reports/report.md`, `reports/contributions.md` — исследовательский отчёт и личный вклад участников.
- `tests/` — собственные тесты команды.

## Формат данных

- `schemas/paper.schema.json`: статья в JSON с упорядоченными `blocks` и уникальными внутри статьи `bid`.
- `schemas/claim_input.schema.json`: JSONL-вход `instance_id`, `paper_id`, `article_path`, `claim`. Во входе **нет** правильной метки или предварительно найденного evidence.
- `schemas/prediction.schema.json`: результат `verdict`, `confidence`, `predicted_eids`, `issue_tags`, `rationale_short`. **`predicted_eids` содержит `bid` блоков статьи** — это сохранённое для единообразия название поля, не отдельный набор `eid`.
- `schemas/student_annotation.schema.json`: разметка человека, исправления и согласованная версия (`supporting_eids` также содержит `bid`).
- `schemas/review.schema.json`: независимая проверка другим участником.

Формат `.jsonl`: один JSON-объект в одной строке, UTF-8. Все строки, относящиеся к одному утверждению, имеют один `instance_id`. `article_path` указывает на путь от корня проекта. Для реальных статей заполните `data/papers/`, а материалы для сдачи — `data/submission/`. Не копируйте синтетические примеры как реальные результаты.

В `data/examples/` лежат синтетические (вымышленные) данные: статья, вход, ручная разметка, ответы моделей, их исправления, финальная разметка и иллюстрация проверки устойчивости. Все файлы в `data/submission/` и `data/robustness/` пока **пусты**, чтобы вы их заполняли сами.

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

## Ожидаемые команды запуска (реализуют студенты)

```bash
python -m pip install -r requirements.txt
python run.py --method baseline --input data/submission/inputs.jsonl --output data/submission/llm_raw.jsonl
python run.py --method agent --input data/submission/inputs.jsonl --output data/submission/agent_raw.jsonl
python scripts/validate.py --kind input --path data/submission/inputs.jsonl
python scripts/check_submission.py --data-dir data/submission
python scripts/score.py --gold data/submission/final_annotations.jsonl --pred data/submission/agent_raw.jsonl
```

Baseline готов к запуску с настроенной моделью и заполненным входным файлом. Для команды `--method agent` нужен модуль Self-check. `scripts/validate.py`, `scripts/check_submission.py` и `scripts/score.py` остаются частью шаблона.

## Запуск LLM-baseline

Установите зависимости из `requirements.txt`. Для baseline и Verification используется API Chat Completions с поддержкой `response_format: {"type": "json_object"}`. Задайте настройки в окружении, из которого запускается Python.

| Переменная | Значение |
| --- | --- |
| `SCIAUDIT_MODEL` | Идентификатор модели у поставщика API. |
| `SCIAUDIT_API_KEY` | Ключ API. Если переменная отсутствует, используется `OPENAI_API_KEY`. |
| `SCIAUDIT_BASE_URL` | Базовый URL API до `/chat/completions`. По умолчанию используется `OPENAI_BASE_URL` или `https://api.openai.com/v1`. |
| `SCIAUDIT_TIMEOUT`, `SCIAUDIT_RETRIES` | Таймаут в секундах и число повторов при временных ошибках. По умолчанию 60 и 2. |
| `SCIAUDIT_TEMPERATURE`, `SCIAUDIT_MAX_COMPLETION_TOKENS` | Необязательные параметры генерации. Если их пропустить, действуют настройки модели. |
| `SCIAUDIT_CONTEXT_BYTES` | Максимальный размер пользовательского JSON-сообщения baseline в байтах UTF-8. По умолчанию 48 000. Подберите лимит под контекст модели с учётом системного промпта и ответа. |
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

`run.py --method agent` подключает функцию `self_check(instance_id, verification, paper)` из будущего `src/self_check.py`. Она получает результат Verification и исходную статью, возвращает итоговую запись по `prediction.schema.json`. В журнале сохраняются найденные `bid`, решение Verification и итоговый вердикт Self-check. Промпты baseline и Verification находятся в `src/prompts.py`.

Автоматические проверки используют синтетические статьи и имитацию ответов API. Реальный запуск на данных для сдачи требует заполненного `data/submission/inputs.jsonl` и доступа к модели.

Не коммитьте API-ключи, секреты и полные тексты статей без права на распространение.
