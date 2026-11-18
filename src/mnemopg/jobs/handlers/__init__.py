from mnemopg.jobs.registry import HandlerRegistry

from mnemopg.jobs.handlers.stubs import register_stubs


def build_registry() -> HandlerRegistry:
    """Единое место, где собирается реестр обработчиков.
    Реальные обработчики добавляются здесь по мере готовности модулей."""
    registry = HandlerRegistry()
    register_stubs(registry)
    return registry
