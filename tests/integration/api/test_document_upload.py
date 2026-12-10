from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from sqlalchemy import select

from mnemopg.api import app as api
from mnemopg.db.models import Document, DocumentVersion, ProcessingJob
from mnemopg.storage.storage_exceptions import (
    ObjectNotFoundError,
    Operation,
    StorageUnavailableError,
)

pytestmark = pytest.mark.integration
MAX_BYTES = 4096


class MemoryStorage:
    def __init__(self):
        self.objects = {}

    def storage_put_object(self, key, content, content_type):
        assert content_type == "application/pdf"
        self.objects[key] = content.read()


@pytest.fixture
def api_client(monkeypatch, session_scope):
    storage = MemoryStorage()
    settings = SimpleNamespace(
        log_level="WARNING",
        # Лимиты теперь читаются из группы documents (см. get_upload_limits).
        documents=SimpleNamespace(
            max_upload_bytes=MAX_BYTES,
            max_filename_length=500,
            read_chunk_bytes=1024 * 1024,
        ),
    )
    monkeypatch.setattr(api, "get_settings", lambda: settings)
    monkeypatch.setattr(
        api,
        "get_db_helper",
        lambda settings: SimpleNamespace(session_scope=session_scope, dispose=lambda: None),
    )
    monkeypatch.setattr(api, "storage_factory", lambda settings: storage)
    with TestClient(api.app) as client:
        yield client, storage


@pytest.fixture
def collection_id(api_client):
    client, _ = api_client
    response = client.post("/collections", json={"name": f"Test {uuid4()}", "description": "PDF uploads"})
    assert response.status_code == 201, response.text
    assert response.json()["description"] == "PDF uploads"
    return response.json()["id"]


def make_pdf(width):
    output = BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=width, height=100)
    writer.write(output)
    return output.getvalue()


def upload(client, url, contents):
    return client.post(url, files={"file": ("sample.pdf", contents, "application/pdf")})


def test_upload_document_and_versions(api_client, collection_id, session_scope):
    client, storage = api_client
    first_pdf, second_pdf = make_pdf(100), make_pdf(200)
    first = upload(client, f"/collections/{collection_id}/documents", first_pdf)
    assert first.status_code == 202, first.text
    initial = first.json()
    document_id = UUID(initial["document_id"])
    url = f"/documents/{document_id}/versions"

    second = upload(client, url, second_pdf)
    assert second.status_code == 202, second.text
    latest = second.json()
    assert initial["version"] == 1
    assert latest["version"] == 2

    # Повторная загрузка уже известного файла: 200, ничего нового не поставлено.
    duplicate = upload(client, url, first_pdf)
    assert duplicate.status_code == 200
    assert duplicate.json() == initial

    with session_scope() as session:
        document = session.get(Document, document_id)
        # Дубликат не делает старую версию текущей.
        assert document.current_version_id == UUID(latest["document_version_id"])
        versions = session.scalars(select(DocumentVersion).where(DocumentVersion.document_id == document_id).order_by(DocumentVersion.version)).all()
        assert len(versions) == 2
        jobs = session.scalars(select(ProcessingJob).where(ProcessingJob.document_version_id.in_([v.id for v in versions]))).all()
        assert len(jobs) == 2
        for version, contents, response in zip(versions, (first_pdf, second_pdf), (initial, latest), strict=True):
            assert str(version.id) == response["document_version_id"]
            assert version.sha256 == response["sha256"] == sha256(contents).hexdigest()
            assert version.size_bytes == len(contents)
            assert version.original_filename == "sample.pdf"
            assert storage.objects[version.storage_key] == contents
            job = session.get(ProcessingJob, UUID(response["job_id"]))
            assert job.document_version_id == version.id
            assert job.type == "ingest_document_version"
            assert job.status == "pending"
            assert job.payload == {"document_version_id": str(version.id)}
        assert len(storage.objects) == 2


def test_reject_invalid_uploads(api_client, collection_id):
    client, storage = api_client
    url = f"/collections/{collection_id}/documents"
    not_pdf = upload(client, url, b"plain text")
    assert not_pdf.status_code == 415
    assert not_pdf.json()["code"] == "unsupported_file_type"
    assert "PDF" in not_pdf.json()["message"]
    too_large = upload(client, url, make_pdf(100) + b" " * MAX_BYTES)
    assert too_large.status_code == 413
    assert too_large.json()["code"] == "file_too_large"
    assert str(MAX_BYTES) in too_large.json()["message"]
    assert storage.objects == {}


def test_unknown_parents(api_client):
    client, storage = api_client
    pdf = make_pdf(100)
    no_collection = upload(client, f"/collections/{uuid4()}/documents", pdf)
    assert no_collection.status_code == 404
    assert no_collection.json()["code"] == "collection_not_found"
    no_document = upload(client, f"/documents/{uuid4()}/versions", pdf)
    assert no_document.status_code == 404
    assert no_document.json()["code"] == "document_not_found"
    # Проверки родителя идут до записи в хранилище.
    assert storage.objects == {}


def test_duplicate_collection_name(api_client):
    client, _ = api_client
    body = {"name": f"Test {uuid4()}", "description": None}
    assert client.post("/collections", json=body).status_code == 201
    conflict = client.post("/collections", json=body)
    assert conflict.status_code == 409
    assert conflict.json()["code"] == "collection_already_exists"


def test_concurrent_uploads_reuse_version(api_client, collection_id):
    client, storage = api_client
    first = upload(client, f"/collections/{collection_id}/documents", make_pdf(100))
    assert first.status_code == 202, first.text
    url = f"/documents/{first.json()['document_id']}/versions"
    contents = make_pdf(200)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first_upload = pool.submit(upload, client, url, contents)
        second_upload = pool.submit(upload, client, url, contents)
        first_result, second_result = first_upload.result(), second_upload.result()
    # Один запрос создал версию, второй получил её же как дубликат.
    assert sorted([first_result.status_code, second_result.status_code]) == [200, 202]
    assert first_result.json() == second_result.json()
    assert first_result.json()["version"] == 2
    # Проигравший в гонке мог успеть загрузить объект до блокировки:
    # тогда в хранилище остаётся сирота (его чистит отдельная задача).
    assert 2 <= len(storage.objects) <= 3


@pytest.mark.parametrize(
    ("exception", "status", "code"),
    [
        (StorageUnavailableError, 503, "service_unavailable"),
        # ObjectNotFoundError при записи это не 404 для клиента, а сбой сервера.
        (ObjectNotFoundError, 500, "internal_error"),
    ],
)
def test_storage_error(api_client, collection_id, session_scope, monkeypatch, exception, status, code):
    client, storage = api_client

    def fail_upload(*args, **kwargs):
        raise exception(op=Operation.PUT)

    monkeypatch.setattr(storage, "storage_put_object", fail_upload)
    response = upload(client, f"/collections/{collection_id}/documents", make_pdf(100))
    assert response.status_code == status
    assert response.json()["code"] == code
    with session_scope() as session:
        assert session.scalar(select(Document).where(Document.collection_id == UUID(collection_id))) is None


def test_job_and_version_roll_back_together(api_client, collection_id, session_scope, monkeypatch):
    client, storage = api_client
    queue = api.app.state.queue
    real_enqueue = queue.enqueue
    inserted = []

    def fail_after_enqueue(*args, **kwargs):
        inserted.append(real_enqueue(*args, **kwargs))
        raise RuntimeError("fail before commit")

    monkeypatch.setattr(queue, "enqueue", fail_after_enqueue)
    # Обработчик на Exception отвечает 500, но TestClient пробрасывает исключение.
    with pytest.raises(RuntimeError, match="fail before commit"):
        upload(client, f"/collections/{collection_id}/documents", make_pdf(100))
    job = inserted[0]
    with session_scope() as session:
        assert session.get(ProcessingJob, job.id) is None
        assert session.get(DocumentVersion, job.document_version_id) is None
        assert session.scalar(select(Document).where(Document.collection_id == UUID(collection_id))) is None
    # Объект загружается до транзакции, поэтому откат БД оставляет сироту.
    assert len(storage.objects) == 1
