# ingestion/__init__.py
"""Public interface of the ingestion module."""

from mnemopg.ingestion.pipeline import (
    DEFAULT_STRATEGY,
    IngestResult,
    ingest_document_version,
)

__all__ = ["DEFAULT_STRATEGY", "IngestResult", "ingest_document_version"]
