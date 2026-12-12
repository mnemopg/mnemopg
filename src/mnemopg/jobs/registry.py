import threading
from collections.abc import Callable

from mnemopg.jobs.models import Task

# Обработчик получает задание и флаг остановки. Долгие обработчики
# проверяют флаг в безопасных точках и бросают Interrupted.
# Возвращаемое значение Worker не использует, поэтому тип object.
Handler = Callable[[Task, threading.Event], object]


class HandlerRegistry:
    """Соответствие «вид задания -> обработчик»."""

    def __init__(self) -> None:
        self._handlers: dict[str, Handler] = {}

    def register(self, kind: str) -> Callable[[Handler], Handler]:
        """Декоратор: @registry.register("ingest_document")."""

        def decorator(handler: Handler) -> Handler:
            self.add(kind, handler)
            return handler

        return decorator

    def add(self, kind: str, handler: Handler) -> None:
        if kind in self._handlers:
            raise ValueError(f"handler for kind {kind!r} already registered")
        self._handlers[kind] = handler

    def get(self, kind: str) -> Handler | None:
        return self._handlers.get(kind)
