# MnemoPG: схема БД (зафиксированная версия)

Версия: 1.0, 08.11.2026. Всего 22 таблицы. Решения блоков A–E приняты командой.

## 1. Принятые решения

### Фундамент

- **Идентификаторы:** uuid везде, включая `processing_jobs`. Генерируются в приложении (`uuid4`), в БД `DEFAULT gen_random_uuid()` как страховка.
- **ORM и драйвер:** SQLAlchemy 2.0 (стиль `Mapped[...]`) + Alembic + psycopg 3 + `pgvector-python`. Режим синхронный.
- **Граница слоя `db`:**
  - репозитории получают `Session` и не коммитят;
  - транзакцией управляет use-case через `session_scope()`;
  - через границу модулей передаются датаклассы или Pydantic-модели, не ORM-объекты;
  - отдельный Unit of Work не вводится.
- **HNSW-индексы:** частичные индексы на каждую embedding-модель создаются управляемой командой, не миграциями. Alembic игнорирует их через `include_object` по префиксу имени.

### Ядро

- `documents.current_version_id` — обычный nullable FK. Принадлежность версии документу проверяет use-case.
- `UNIQUE (document_id, sha256)`: повторная загрузка того же файла возвращает существующую версию. Вставка через `ON CONFLICT DO NOTHING RETURNING`, затем `SELECT`.
- `UNIQUE (document_id, version)`: номер берётся как `max(version) + 1` без блокировок; при `IntegrityError` один повтор или ответ 409.
- Загрузка файла с хэшем архивной версии возвращает её и снимает `archived_at`.
- Порядок загрузки: сначала объект в хранилище, затем в одной транзакции строка версии и задание. Сирота-объект (сбой между шагами) удаляется заданием `cleanup_storage`.
- У `document_versions` нет поля `status`.
- Версия, на которую ссылается замороженный snapshot, не удаляется физически, а архивируется (`archived_at`).

### Производные данные

- Готовность индекса хранится в `index_builds` по паре (версия документа, профиль индекса).
- Нет `parsed_pages`: источники берутся из `chunks`, полный текст разбора читается из артефакта в хранилище.
- Нет денормализации `chunking_run_id` в `embeddings`: фильтр по чанкингу идёт через join с `chunks`.
- `params_hash` — SHA-256 от канонического JSON (`sort_keys=True`, компактные разделители). Одна функция на весь проект.
- Нет `text_sha256` в `parsed_documents`: строка неизменяема по своему ключу.

### Конфигурации

- Нет таблицы `prompt_templates`: шаблоны лежат в репозитории, в конфигурации хранится строка `prompt_version`.
- Одна таблица `retrieval_configs`; параметры генерации одним `generation jsonb` (nullable, NULL = без LLM).

### Оценка и эксперименты

- Найденные чанки хранятся как JSONB в `evaluation_results.retrieved` с копией координат и текста; FK на `chunks` нет, поэтому очистка чанков результаты не ломает.
- Нет таблиц `provider_calls` и `evidence_resolutions`. Стоимость пишется в `experiment_runs.cost`, токены в `evaluation_results.usage`. Сопоставление цитат с текстом считается в памяти при оценке.
- `experiment_runs.metrics_summary` (jsonb) хранит агрегаты метрик запуска.
- Составных FK нет: согласованность `retrieval_config` с `index_profile` и пары документ/версия в snapshot проверяет код.
- Правило «один `split` на все версии документа в snapshot» проверяется кодом при заморозке.
- Ground truth хранится как `(document_version_id, page, quote)`, где quote — дословная цитата из PDF. Манифест snapshot ссылается на версии через sha256 (переносимость между БД).

### Прочее

- Статусы: `text` + `CHECK`, не enum PostgreSQL.
- Неизменяемость (версии, конфигурации, вопросы, эталоны, замороженные snapshots): только на уровне приложения и тестов, без триггеров.
- Очистка чанков экспериментов: вручную скриптом по `chunking_run`.
- Мультитенантность и авторизация вне MVP.

## 2. Общие соглашения

- **PK:** `id uuid`; исключения: составные PK в связующих таблицах.
- **Время:** `timestamptz`; `created_at DEFAULT now()`.
- **Хэши:** `text`, 64 hex-символа, `CHECK (col ~ '^[0-9a-f]{64}$')`.
- **Имена ограничений:** через `naming_convention` метаданных SQLAlchemy (`pk_`, `fk_`, `uq_`, `ck_`, `ix_`).
- **Миграции:** обратимые (`downgrade`).
- **Ошибки:** в БД только безопасное краткое описание, без traceback; секретов в БД нет.

## 3. Сущности

### 3.1. Ядро

**collections**

| Поле | Тип | Ограничения |
| --- | --- | --- |
| id | uuid | PK |
| name | text | NOT NULL, UNIQUE |
| description | text | |
| active_retrieval_config_id | uuid | nullable, FK → retrieval_configs |
| created_at | timestamptz | NOT NULL |

**documents**

| Поле | Тип | Ограничения |
| --- | --- | --- |
| id | uuid | PK |
| collection_id | uuid | NOT NULL, FK → collections (не меняется) |
| filename | text | NOT NULL |
| source | text | |
| doc_type | text | |
| license | text | |
| group_key | text | nullable (NULL = документ сам себе группа) |
| current_version_id | uuid | nullable, FK → document_versions |
| created_at | timestamptz | NOT NULL |

**document_versions** (неизменяемые)

| Поле | Тип | Ограничения |
| --- | --- | --- |
| id | uuid | PK |
| document_id | uuid | NOT NULL, FK → documents |
| version | int | NOT NULL, CHECK (version >= 1) |
| sha256 | text | NOT NULL, CHECK формата |
| storage_key | text | NOT NULL, UNIQUE |
| size_bytes | bigint | NOT NULL, CHECK (> 0) |
| content_type | text | NOT NULL |
| page_count | int | nullable до разбора |
| archived_at | timestamptz | nullable |
| created_at | timestamptz | NOT NULL |

Ограничения: `UNIQUE (document_id, version)`, `UNIQUE (document_id, sha256)`.
Ключ в хранилище: `documents/{document_id}/{id}/original.pdf`.

**processing_jobs**

| Поле | Тип | Ограничения |
| --- | --- | --- |
| id | uuid | PK |
| type | text | NOT NULL (`process_document`, `cleanup_storage`, `run_experiment`, …) |
| payload | jsonb | NOT NULL |
| payload_version | int | NOT NULL |
| dedup_key | text | nullable |
| status | text | `queued` / `running` / `succeeded` / `failed` / `cancelled` |
| priority | int | NOT NULL |
| run_after | timestamptz | NOT NULL |
| attempts, max_attempts | int | NOT NULL |
| locked_by | text | |
| heartbeat_at | timestamptz | |
| stage | text | |
| progress_done, progress_total | int | |
| cancel_requested | boolean | NOT NULL DEFAULT false |
| result | jsonb | |
| error_code, error_message | text | |
| created_at, started_at, finished_at | timestamptz | |

Индексы: частичный `UNIQUE (dedup_key) WHERE status IN ('queued','running')`; индекс захвата `(priority, created_at) WHERE status = 'queued'`.
Захват: `FOR UPDATE SKIP LOCKED`; аренда с heartbeat; retry с backoff через `run_after`; доставка «минимум один раз», обработчики идемпотентны. Все переходы статусов — условные `UPDATE` с проверкой `locked_by` и статуса. Задание создаётся в одной транзакции с доменной записью.

### 3.2. Производные данные

**parsed_documents**

| Поле | Тип | Ограничения |
| --- | --- | --- |
| id | uuid | PK |
| document_version_id | uuid | NOT NULL, FK → document_versions |
| parser_name, parser_version | text | NOT NULL |
| params | jsonb | NOT NULL |
| params_hash | text | NOT NULL |
| storage_key | text | NOT NULL (артефакт разбора) |
| page_count, text_length | int | |
| status | text | набор значений не определён |
| created_at | timestamptz | NOT NULL |

`UNIQUE (document_version_id, parser_name, parser_version, params_hash)`.

**chunking_runs**

| Поле | Тип | Ограничения |
| --- | --- | --- |
| id | uuid | PK |
| parsed_document_id | uuid | NOT NULL, FK → parsed_documents |
| strategy | text | NOT NULL |
| params | jsonb | NOT NULL |
| params_hash | text | NOT NULL |
| chunk_count | int | |
| created_at | timestamptz | NOT NULL |

`UNIQUE (parsed_document_id, strategy, params_hash)`.

**chunks**

| Поле | Тип | Ограничения |
| --- | --- | --- |
| id | uuid | PK |
| chunking_run_id | uuid | NOT NULL, FK → chunking_runs |
| ord | int | NOT NULL |
| text | text | NOT NULL |
| page_start, page_end | int | NOT NULL, CHECK (page_start <= page_end) |
| char_start, char_end | int | NOT NULL, CHECK (0 <= char_start AND char_start < char_end); смещения в тексте своего parsed_document |
| created_at | timestamptz | NOT NULL |

`UNIQUE (chunking_run_id, ord)`.

**embedding_models**

| Поле | Тип | Ограничения |
| --- | --- | --- |
| id | uuid | PK |
| provider, name, revision | text | NOT NULL |
| dim | int | NOT NULL, CHECK (> 0) |
| metric | text | `cosine` / `l2` / `ip` |
| normalized | boolean | NOT NULL |
| params | jsonb | NOT NULL |
| params_hash | text | NOT NULL |
| created_at | timestamptz | NOT NULL |

`UNIQUE (provider, name, revision, params_hash)`.

**embeddings**

| Поле | Тип | Ограничения |
| --- | --- | --- |
| chunk_id | uuid | FK → chunks |
| embedding_model_id | uuid | FK → embedding_models |
| embedding | vector | без размерности; длину проверяет приложение по embedding_models.dim |
| created_at | timestamptz | NOT NULL |

PK `(chunk_id, embedding_model_id)`.
Индексы: частичные HNSW на выражении с приведением типа (`WHERE embedding_model_id = ...`), создаются командой на модель; запрос обязан дословно повторять выражение и условие индекса. В экспериментах точный поиск без ANN-индекса. Свыше 2000 измерений нужен `halfvec` (до 4000).

**index_builds**

| Поле | Тип | Ограничения |
| --- | --- | --- |
| id | uuid | PK |
| document_version_id | uuid | NOT NULL, FK → document_versions |
| index_profile_id | uuid | NOT NULL, FK → index_profiles |
| status | text | `pending` / `running` / `ready` / `failed` |
| error_code | text | |
| created_at, finished_at | timestamptz | |

`UNIQUE (document_version_id, index_profile_id)`.
`documents.current_version_id` ставится, когда первая сборка индекса для активного профиля стала `ready`.

### 3.3. Конфигурации (неизменяемые)

**index_profiles**

| Поле | Тип | Ограничения |
| --- | --- | --- |
| id | uuid | PK |
| parser_name, parser_version | text | NOT NULL |
| parser_params | jsonb | NOT NULL |
| chunking_strategy | text | NOT NULL |
| chunking_params | jsonb | NOT NULL |
| embedding_model_id | uuid | NOT NULL, FK → embedding_models |
| profile_hash | text | NOT NULL, UNIQUE |
| created_at | timestamptz | NOT NULL |

**retrieval_configs**

| Поле | Тип | Ограничения |
| --- | --- | --- |
| id | uuid | PK |
| index_profile_id | uuid | NOT NULL, FK → index_profiles |
| top_k | int | NOT NULL, CHECK (> 0) |
| metric | text | NOT NULL |
| filters | jsonb | NOT NULL DEFAULT '{}' |
| reranking | jsonb | nullable |
| generation | jsonb | nullable: провайдер, модель, ревизия, параметры, prompt_version, размер контекста (NULL = без LLM) |
| config_hash | text | NOT NULL, UNIQUE |
| created_at | timestamptz | NOT NULL |

### 3.4. Оценка

**evaluation_datasets**

| Поле | Тип | Ограничения |
| --- | --- | --- |
| id | uuid | PK |
| name | text | NOT NULL, UNIQUE |
| description | text | |
| created_at | timestamptz | NOT NULL |

**dataset_snapshots**

| Поле | Тип | Ограничения |
| --- | --- | --- |
| id | uuid | PK |
| dataset_id | uuid | NOT NULL, FK → evaluation_datasets |
| status | text | `draft` / `frozen` |
| manifest_sha256 | text | nullable |
| parent_snapshot_id | uuid | nullable, FK → dataset_snapshots |
| created_at, frozen_at | timestamptz | |

`CHECK`: при `status = 'frozen'` поля `manifest_sha256` и `frozen_at` обязательны.

**snapshot_documents**

| Поле | Тип | Ограничения |
| --- | --- | --- |
| snapshot_id | uuid | FK → dataset_snapshots |
| document_version_id | uuid | FK → document_versions |
| split | text | `validation` / `holdout` |

PK `(snapshot_id, document_version_id)`.
Единица разбиения — документ или группа (`group_key`), не версия. Способ разбиения (по документам или разделам) отложен.

**questions** (неизменяемые)

| Поле | Тип | Ограничения |
| --- | --- | --- |
| id | uuid | PK |
| text | text | NOT NULL |
| reference_answer | text | NOT NULL |
| supersedes_id | uuid | nullable, FK → questions |
| created_at | timestamptz | NOT NULL |

**snapshot_questions**

| Поле | Тип | Ограничения |
| --- | --- | --- |
| snapshot_id | uuid | FK → dataset_snapshots |
| question_id | uuid | FK → questions |

PK `(snapshot_id, question_id)`.

**question_evidence** (неизменяемые)

| Поле | Тип | Ограничения |
| --- | --- | --- |
| id | uuid | PK |
| question_id | uuid | NOT NULL, FK → questions |
| document_version_id | uuid | NOT NULL, FK → document_versions |
| page | int | NOT NULL, CHECK (page >= 1) |
| quote | text | NOT NULL (дословная цитата из PDF) |
| created_at | timestamptz | NOT NULL |

### 3.5. Эксперименты

**experiments**

| Поле | Тип | Ограничения |
| --- | --- | --- |
| id | uuid | PK |
| name | text | NOT NULL |
| description | text | |
| created_at | timestamptz | NOT NULL |

**autotuning_runs** (создаётся последней миграцией)

| Поле | Тип | Ограничения |
| --- | --- | --- |
| id | uuid | PK |
| experiment_id | uuid | NOT NULL, FK → experiments |
| snapshot_id | uuid | NOT NULL, FK → dataset_snapshots |
| objective | jsonb | NOT NULL (конфигурируемая целевая функция) |
| search_space | jsonb | NOT NULL |
| status | text | `queued` / `running` / `succeeded` / `failed` / `cancelled` |
| error | text | |
| created_at, started_at, finished_at | timestamptz | |

**experiment_runs**

| Поле | Тип | Ограничения |
| --- | --- | --- |
| id | uuid | PK |
| experiment_id | uuid | NOT NULL, FK → experiments |
| autotuning_run_id | uuid | nullable, FK → autotuning_runs |
| snapshot_id | uuid | NOT NULL, FK → dataset_snapshots (должен быть `frozen`, проверяет код) |
| split | text | `validation` / `holdout` |
| index_profile_id | uuid | NOT NULL, FK → index_profiles |
| retrieval_config_id | uuid | NOT NULL, FK → retrieval_configs (согласованность с профилем проверяет код) |
| git_sha | text | NOT NULL |
| provider_revisions | jsonb | ревизии embedding-модели и LLM, которые вернул провайдер |
| status | text | `queued` / `running` / `succeeded` / `failed` / `cancelled` |
| metrics_summary | jsonb | |
| cost | numeric(12,6) | |
| error | text | |
| started_at, finished_at | timestamptz | |

**evaluation_results**

| Поле | Тип | Ограничения |
| --- | --- | --- |
| id | uuid | PK |
| experiment_run_id | uuid | NOT NULL, FK → experiment_runs |
| question_id | uuid | NOT NULL, FK → questions |
| retrieved | jsonb | NOT NULL DEFAULT '[]'; элементы: rank, score, chunk_id, document_version_id, page_start/end, char_start/end, text |
| generated_answer | text | nullable |
| metrics | jsonb | |
| judge | jsonb | |
| usage | jsonb | токены |
| latency_ms | int | |
| error | text | |
| created_at | timestamptz | NOT NULL |

`UNIQUE (experiment_run_id, question_id)`.

## 4. Связи и ON DELETE

| Дочерняя колонка → родитель | Кратность | ON DELETE |
| --- | --- | --- |
| documents.collection_id → collections | N:1 | RESTRICT |
| collections.active_retrieval_config_id → retrieval_configs | N:1, nullable | SET NULL |
| document_versions.document_id → documents | N:1 | CASCADE |
| documents.current_version_id → document_versions | N:1, nullable | SET NULL |
| parsed_documents.document_version_id → document_versions | N:1 | CASCADE |
| chunking_runs.parsed_document_id → parsed_documents | N:1 | CASCADE |
| chunks.chunking_run_id → chunking_runs | N:1 | CASCADE |
| embeddings.chunk_id → chunks | N:1 | CASCADE |
| embeddings.embedding_model_id → embedding_models | N:1 | RESTRICT |
| index_builds.document_version_id → document_versions | N:1 | CASCADE |
| index_builds.index_profile_id → index_profiles | N:1 | RESTRICT |
| index_profiles.embedding_model_id → embedding_models | N:1 | RESTRICT |
| retrieval_configs.index_profile_id → index_profiles | N:1 | RESTRICT |
| dataset_snapshots.dataset_id → evaluation_datasets | N:1 | RESTRICT |
| dataset_snapshots.parent_snapshot_id → dataset_snapshots | N:1, nullable | RESTRICT |
| snapshot_documents.snapshot_id → dataset_snapshots | N:1 | CASCADE |
| snapshot_documents.document_version_id → document_versions | N:1 | RESTRICT |
| snapshot_questions.snapshot_id → dataset_snapshots | N:1 | CASCADE |
| snapshot_questions.question_id → questions | N:1 | RESTRICT |
| question_evidence.question_id → questions | N:1 | RESTRICT |
| question_evidence.document_version_id → document_versions | N:1 | RESTRICT |
| questions.supersedes_id → questions | N:1, nullable | RESTRICT |
| autotuning_runs.experiment_id → experiments | N:1 | CASCADE |
| autotuning_runs.snapshot_id → dataset_snapshots | N:1 | RESTRICT |
| experiment_runs.experiment_id → experiments | N:1 | CASCADE |
| experiment_runs.autotuning_run_id → autotuning_runs | N:1, nullable | SET NULL |
| experiment_runs.snapshot_id → dataset_snapshots | N:1 | RESTRICT |
| experiment_runs.index_profile_id → index_profiles | N:1 | RESTRICT |
| experiment_runs.retrieval_config_id → retrieval_configs | N:1 | RESTRICT |
| evaluation_results.experiment_run_id → experiment_runs | N:1 | CASCADE |
| evaluation_results.question_id → questions | N:1 | RESTRICT |

Каскад удаления документа блокируется `RESTRICT` из замороженных snapshots. Поэтому версию, на которую они ссылаются, приложение архивирует (`archived_at`); физическое удаление объектов выполняет задание `cleanup_storage`.

Циклическая ссылка `documents` ↔ `document_versions`: `current_version_id` добавляется отдельным `op.create_foreign_key` после создания обеих таблиц; в ORM связь помечается `post_update=True`.

## 5. Порядок миграций

| № | Содержимое |
| --- | --- |
| 0001 | расширение `vector` |
| 0002 | ядро: collections, documents, document_versions, processing_jobs (+ отдельный FK documents.current_version_id) |
| 0003 | производные данные: parsed_documents, chunking_runs, chunks, embedding_models, embeddings |
| 0004 | конфигурации: index_profiles, retrieval_configs, index_builds (+ FK collections.active_retrieval_config_id) |
| 0005 | оценка: evaluation_datasets, dataset_snapshots, snapshot_documents, questions, snapshot_questions, question_evidence |
| 0006 | эксперименты: experiments, experiment_runs (колонка autotuning_run_id без FK), evaluation_results |
| 0007 | autotuning_runs (+ FK experiment_runs.autotuning_run_id) |

Для каждой миграции: DDL, ограничения, индексы, `downgrade`, тесты на ограничения (дубликаты, CHECK, уникальность).

## 6. Открытые вопросы

- Разбиение validation/holdout (по документам или разделам): после формирования корпуса из 30–50 документов.
- Прототип до первой миграции: поведение `Vector()` без размерности, autogenerate Alembic, `include_object` для HNSW-индексов, точный синтаксис и классы операторов HNSW для нужной метрики, фильтрация вместе с HNSW (итеративное сканирование в актуальной версии).
- Версия PostgreSQL.
- Набор значений `parsed_documents.status`.
- Публичные интерфейсы слоя `db` (после ER-диаграммы).
- Таблицы под гибридный поиск (`tsvector`) и reranking: вне первой итерации; схему `chunks` не ломать.
