# MnemoPG

## Запуск через Docker Compose

Создайте `.env` из `.env.example` и `.env.api` из `.env.api.example`,
если этих файлов ещё нет. Замените примеры пароля PostgreSQL и ключей RustFS
в обоих файлах. Учётные данные должны совпадать. Имена хостов `db` и `rustfs`
рассчитаны на запуск внутри Compose.

Для обработки PDF выберите `MNEMO_EMBEDDINGS_BACKEND` в `.env.api` и заполните
соответствующую группу настроек. Без неё Worker запускается, но задания
обработки PDF завершаются с `PermanentError`.

```sh
docker compose config -q
docker compose up --build -d
```

## Локальные эмбеддинги

Для `local` укажите доступный из Worker сервер с OpenAI-совместимым API.
Ollama запускается отдельно. Замените адрес в примере на адрес своего сервера.

`embed_documents()` принимает исходные чанки. В `embed_queries()` передавайте
исходные вопросы. Для Qwen3 можно включить инструкцию из `.env.api.example`.
Без неё запросы передаются без изменений. Подробнее в
[решении о подготовке запросов](docs/architecture/decisions/ADR_embedding_queries.md).

## Эмбеддинги Qwen

Провайдер использует Qwen `text-embedding-v4` через совместимый API Alibaba Cloud Model Studio. По умолчанию он возвращает векторы размерности 1024 и отправляет не более 10 текстов за запрос.

В `.env.api` или окружении задайте `MNEMO_QWEN_EMBEDDINGS__API_KEY` и `MNEMO_QWEN_EMBEDDINGS__BASE_URL`. Для URL используйте адрес совместимого API вашего workspace, включая путь `/compatible-mode/v1`. Ключ должен соответствовать региону workspace. См. [документацию Model Studio](https://www.alibabacloud.com/help/en/model-studio/embedding-interfaces-compatible-with-openai).

Worker выбирает провайдер через `build_embedding_provider(get_settings())`
из `mnemopg.embeddings`. Для эксперимента с локальным сервером достаточно
передать `LocalEmbeddingSettings` в `build_local_embedding_provider()`
из того же пакета. Для записи векторов вызовите
`embed_chunking_run(session, chunking_run_id, provider)`. Транзакцией управляет вызывающий код. При смене размерности задайте новую ревизию через `MNEMO_QWEN_EMBEDDINGS__VERSION`, чтобы новые векторы записывались под отдельной версией модели.

Для проверки повторной записи задайте `TEST_DATABASE_URL` на отдельную базу PostgreSQL с pgvector и суффиксом `_test`, затем запустите `uv run pytest -m integration tests/integration/embeddings`. Тест подменяет ответ Qwen и проверяет запись в PostgreSQL.

## Вопросы по документам

`POST /collections/{collection_id}/ask` ищет фрагменты документов коллекции и отвечает на вопрос через LLM с указанием источников.

```bash
curl -X POST http://localhost:8000/collections/<collection_id>/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Какие существенные характеристики у облачных вычислений?", "top_k": 5}'
```

Ответ:

```json
{
  "answer": "Выделяют пять характеристик: самообслуживание по запросу, ... [S1].",
  "sufficient": true,
  "cited": true,
  "sources": [
    {
      "number": 1,
      "document_title": "NIST SP 800-145",
      "page_start": 2,
      "page_end": 2,
      "quote": "On-demand self-service. A consumer can unilaterally provision ...",
      "score": 0.81,
      "chunk_id": "…",
      "document_id": "…",
      "document_version_id": "…",
      "char_start": 1520,
      "char_end": 2520
    }
  ],
  "provider": "llm",
  "model_name": "qwen-plus",
  "truncated": false,
  "prompt_version": "answer-v2"
}
```

- Ссылка `[S1]` указывает на источник с `number: 1`. Сервис удаляет ссылки на отсутствующие фрагменты. Индексы вроде `array[1]` сохраняются.
- `quote` содержит выдержку из показанного модели текста. Координаты относятся ко всему исходному чанку.
- `sufficient: false` означает, что контекст пуст или модель вернула `NO_ANSWER`. Тогда `sources` пуст. При пустом контексте вызова LLM нет.
- При `sufficient: true` и `cited: false` сервис возвращает все показанные фрагменты. При `cited: true` возвращаются только упомянутые источники в порядке первого упоминания. Оба флага не гарантируют фактическую точность.
- `truncated: true` означает, что модель сообщила об исчерпании лимита токенов. Ответ может быть неполным.
- Ошибки валидации запроса во всём API возвращают HTTP 422 с полями `code` и `message`. Код ошибки FastAPI — `validation_error`.

### Настройки

Вопрос превращается в вектор той же моделью эмбеддингов, что и документы при загрузке, поэтому нужны настройки эмбеддингов (раздел выше) и LLM:

| Переменная | По умолчанию | Описание |
| --- | --- | --- |
| `MNEMO_LLM__BASE_URL` | обязательно | адрес OpenAI-совместимого API до `/v1` |
| `MNEMO_LLM__MODEL_NAME` | обязательно | имя модели на сервере |
| `MNEMO_LLM__API_KEY` | нет | ключ; для локального сервера обычно не нужен |
| `MNEMO_LLM__PROVIDER_NAME` | `llm` | метка провайдера в ответе и логах |
| `MNEMO_LLM__TIMEOUT_SECONDS` | `60` | таймаут запроса к модели |
| `MNEMO_LLM__MAX_ATTEMPTS` | `2` | попытки при временных ошибках |
| `MNEMO_LLM__TEMPERATURE` | `0.0` | температура генерации |
| `MNEMO_LLM__MAX_TOKENS` | `800` | максимальная длина ответа |
| `MNEMO_GENERATION__TOP_K` | `5` | лимит при отсутствии `top_k` в запросе и профиля коллекции |
| `MNEMO_GENERATION__MIN_SCORE` | `0.0` | фрагменты с косинусной близостью ниже не показываются модели |
| `MNEMO_GENERATION__MAX_CONTEXT_CHARS` | `12000` | лимит контекста в символах |
| `MNEMO_GENERATION__MAX_QUOTE_CHARS` | `300` | длина опорного фрагмента |

Облачный Qwen (тот же workspace, что для эмбеддингов):

```
MNEMO_LLM__BASE_URL=https://<адрес workspace>/compatible-mode/v1
MNEMO_LLM__API_KEY=<ключ>
MNEMO_LLM__MODEL_NAME=<имя модели, например qwen-plus>
```

Локальная модель через Ollama:

```
MNEMO_LLM__BASE_URL=http://<хост>:11434/v1
MNEMO_LLM__MODEL_NAME=<модель, например qwen3:8b>
MNEMO_LLM__PROVIDER_NAME=ollama
MNEMO_LLM__TIMEOUT_SECONDS=120
```

Без настроек LLM или эмбеддингов endpoint отвечает `503` с кодом `provider_not_configured`. Временная недоступность провайдера даёт `503`, ошибочный ответ провайдера `502`, неизвестная коллекция `404`.

### Какие данные уходят провайдеру

При облачном провайдере текст вопроса и найденные фрагменты документов передаются третьей стороне (провайдеру LLM, а вопрос ещё и провайдеру эмбеддингов). Размещение PostgreSQL и хранилища на своих серверах не означает, что данные не покидают инфраструктуру. Чтобы данные оставались внутри, используйте локальные модели. В логи сервиса вопрос, фрагменты, ответ и ключи не пишутся.

Решения и ограничения описаны в `docs/architecture/decisions/ADR_generation.md`.

## Активный профиль коллекции

Перед обновлением API и Worker примените миграции до
`0004_collection_profile` включительно. У существующих коллекций колонка
`active_retrieval_profile` изначально пуста. Они используют настройки
приложения, стандартную стратегию чанкинга и cosine.

[Автоподбор профиля](docs/experiments/README.md#автоподбор-профиля-коллекции-для-47)
по умолчанию активирует победителя после проверки holdout и состава коллекции.
Для оценки без активации используйте `--no-apply`. Профиль определяет модель
эмбеддингов, параметры запроса, размер и перекрытие чанков, метрику и лимит
поиска. Worker применяет его при обработке новых версий документов.

В `/ask` явный `top_k` (1–20) имеет приоритет над значением профиля.
Если оба отсутствуют, действует `MNEMO_GENERATION__TOP_K`. Для cosine
порог `MNEMO_GENERATION__MIN_SCORE` действует и с профилем. Если подходящих
фрагментов нет, LLM не вызывается. Для L2 и inner product порога нет.

Адрес и ключ задаются в настройках развёртывания. Если выбранный backend
не настроен, API возвращает 503 с кодом `provider_not_configured`, а Worker
завершает задание с постоянной ошибкой. Повреждённый профиль приводит
к общему ответу 500 и постоянной ошибке Worker.
