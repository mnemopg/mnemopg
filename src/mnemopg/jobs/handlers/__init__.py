from mnemopg.jobs.handlers.stubs import register_stubs
from mnemopg.jobs.names import INGEST_JOB
from mnemopg.jobs.registry import Handler, HandlerRegistry


def build_registry(ingest: Handler | None = None) -> HandlerRegistry:
    """Единое место, где собирается реестр обработчиков.
    Реальные обработчики добавляются здесь по мере готовности модулей.

    Обработчики предметных модулей приходят готовыми (с подставленными
    зависимостями): jobs не должен импортировать предметные модули (ADR D-16)."""
    registry = HandlerRegistry()
    register_stubs(registry)
    if ingest is not None:
        registry.add(INGEST_JOB, ingest)
    return registry
