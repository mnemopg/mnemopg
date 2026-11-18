import threading

from mnemopg.jobs.errors import Interrupted, PermanentError, TransientError
from mnemopg.jobs.models import Task
from mnemopg.jobs.registry import HandlerRegistry


def noop(task: Task, stop: threading.Event) -> None:
    """Мгновенный успех."""


def sleep(task: Task, stop: threading.Event) -> None:
    """Долгая работа с проверкой остановки на каждом шаге.
    payload: steps (по умолчанию 10), step_sec (по умолчанию 0.1)."""
    for _ in range(task.payload.get("steps", 10)):
        if stop.is_set():
            raise Interrupted
        # wait вместо sleep: шаг прерывается сразу после остановки
        if stop.wait(task.payload.get("step_sec", 0.1)):
            raise Interrupted


def flaky(task: Task, stop: threading.Event) -> None:
    """Временная ошибка первые fail_times попыток, затем успех.
    payload: fail_times (по умолчанию 1)."""
    if task.attempts <= task.payload.get("fail_times", 1):
        raise TransientError("temporary failure")


def broken(task: Task, stop: threading.Event) -> None:
    """Постоянная ошибка: повторов быть не должно."""
    raise PermanentError("bad input")


def register_stubs(registry: HandlerRegistry) -> None:
    registry.add("stub.noop", noop)
    registry.add("stub.sleep", sleep)
    registry.add("stub.flaky", flaky)
    registry.add("stub.broken", broken)
