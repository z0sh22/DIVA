# Часть 3 — Self-check + Robustness

Этот пакет дополняет DIVA-main из присланного архива. Распакуйте файлы поверх той же версии проекта, сохраняя пути. Если коллеги уже изменили общие файлы, перенесите изменения вручную (особенно run.py, src/prompts.py, src/validation.py). Не заменяйте их более свежую работу целиком.

## Установка и тесты

Из корня проекта:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt pytest
python -m pytest -q
python scripts/validate.py --kind input --path data/examples/inputs.jsonl
python scripts/validate.py --kind prediction --path data/examples/agent_raw.jsonl --inputs data/examples/inputs.jsonl
```

Self-check использует существующий LLMClient и настройки SCIAUDIT_MODEL, SCIAUDIT_API_KEY, SCIAUDIT_BASE_URL и остальные параметры команды. Ключ не коммитить. Установка переменных описана в исходном README.md. Для реального запуска на синтетическом примере:

```bash
python run.py --method agent --input data/examples/inputs.jsonl --output outputs/self_check_smoke.jsonl --log logs/self_check_smoke.log
python scripts/validate.py --kind prediction --path outputs/self_check_smoke.jsonl --inputs data/examples/inputs.jsonl
```

Self-check получает instance_id, verification, paper; проверяет ссылки и несовпадающий текст, делает отдельный запрос к модели с полной статьёй, валидирует итоговую prediction и записывает предварительное и окончательное решения, причины (rationale_short) и факт изменений в лог. Ошибка API или некорректный JSON не превращается в insufficient. Полная статья должна помещаться в контекст модели; при превышении лимита запуск завершится ошибкой, а не научным вердиктом. Это решение выбрано для независимой проверки всех блоков; оно увеличивает контекстный бюджет агента относительно baseline и должно быть отражено в отчёте. run.py передаёт один и тот же клиент обеим стадиям. Интерфейс agent.py не изменён.

## Реальный robustness-эксперимент

1. После согласования итоговой разметки и фиксации версии агента выберите минимум 8 реальных claims. Сохраните хеш коммита, модель, параметры, контекстные ограничения. Не настраивайте агент на контрольной статье.
2. Создайте `data/robustness/edits.jsonl`. Для каждого исходного ID вручную запишите перефразирование, которое не меняет числа, условия, смысл. Другой участник должен проверить эквивалентность обоих вариантов. Только после проверки установите true и реальный ID проверяющего. Пример формата (не готовая разметка):

```json
{"instance_id":"REPLACE_ME","paraphrase":"REPLACE_ME","semantic_equivalence_checked":false,"checked_by":"REPLACE_ME"}
```

3. Подготовьте данные (форматирование добавляет переводы строк вокруг текста каждого блока, сохраняя все символы исходного текста, порядок, bid и метаданные):

```bash
python scripts/robustness.py prepare --inputs data/submission/inputs.jsonl --edits data/robustness/edits.jsonl
```

Скрипт создаёт original_inputs.jsonl, inputs.jsonl (16 вариантов при 8 оригиналах), manifest.jsonl и отдельные JSON статей в papers/. Перед запуском проверьте манифест и фактическую эквивалентность. Скрипт не может автоматически подтвердить научную эквивалентность перефразирования.

```bash
python run.py --method agent --input data/robustness/original_inputs.jsonl --output data/robustness/original_predictions.jsonl --log logs/robustness_original.log
python run.py --method agent --input data/robustness/inputs.jsonl --output data/robustness/predictions.jsonl --log logs/robustness_variants.log
python scripts/validate.py --kind prediction --path data/robustness/original_predictions.jsonl --inputs data/robustness/original_inputs.jsonl
python scripts/validate.py --kind prediction --path data/robustness/predictions.jsonl --inputs data/robustness/inputs.jsonl
python scripts/validate.py --kind annotation --path data/submission/final_annotations.jsonl --inputs data/submission/inputs.jsonl
python scripts/robustness.py score --original data/robustness/original_predictions.jsonl --variants data/robustness/predictions.jsonl --gold data/submission/final_annotations.jsonl --manifest data/robustness/manifest.jsonl --output outputs/robustness_metrics.json
```

Не передавайте gold агенту; он используется только при подсчёте метрик. При стохастической модели по возможности повторите три раза с отдельными файлами логов и предсказаний. Метрики отдельно для каждого преобразования: доля совпадения вердиктов, точного совпадения наборов bid, accuracy исходных и изменённых ответов (числители и знаменатели). В cases сохранены ответы для ручного анализа. Разберите минимум два реальных случая с цитатами из статьи и объяснениями изменений или устойчивости; не выдумывайте результаты.

## Перед коммитом

- Проверьте тесты и настоящий API-вызов. Проверьте git diff и отсутствие ключей.
- Согласуйте с коллегами общий клиент и контекстный бюджет, зафиксируйте настройки.
- Добавьте свой вклад в reports/contributions.md под своим именем (не присваивайте себе чужой код). Разберитесь в коде и адаптируйте его самостоятельно для защиты.
- Проверьте ответы baseline и агента на своих claims, сохраните исправления и реальное время, проведите независимую проверку чужих claims.
- Реальные данные, подтверждения участников, результаты эксперимента и аналитический отчёт в пакете не заполнены. Тесты с Mock проверяют программную логику, не качество научной разметки.
