# Интеграционные тесты

- PostgreSQL с pgvector — задайте `TEST_DATABASE_URL` для отдельной базы с суффиксом `_test` и запустите `uv run pytest -m integration`. В CI этот набор использует временный контейнер PostgreSQL.
- RustFS — поднимите RustFS через Compose, подготовьте тестовый бакет и экспортируйте `MNEMO_STORAGE__ENDPOINT_URL`, `MNEMO_STORAGE__ACCESS_KEY`, `MNEMO_STORAGE__SECRET_ACCESS_KEY`, `MNEMO_STORAGE__REGION`, `MNEMO_STORAGE__SERVICE` и `MNEMO_STORAGE__BUCKET_NAME`. Запустите `uv run pytest -m rustfs`. При отсутствии настроек или соединения тест пропускается. Ошибки доступа, возвращённые сервером, приводят к падению теста.
- Быстрый прогон — `uv run pytest -m "not integration and not rustfs"`.
