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
