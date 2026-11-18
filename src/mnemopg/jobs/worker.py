import logging
import random
import threading
from collections.abc import Callable
from datetime import timedelta

from mnemopg.jobs.errors import Interrupted, default_is_retryable
from mnemopg.jobs.models import Task
from mnemopg.jobs.queue import Queue
from mnemopg.jobs.registry import HandlerRegistry

logger = logging.getLogger(__name__)

_MAX_ERROR_LEN = 1000


class Worker:
    def __init__(
        self,
        queue: Queue,
        registry: HandlerRegistry,
        owner: str,
        *,
        poll_interval: float = 1.0,
        lease: timedelta = timedelta(seconds=30),
        base_backoff: timedelta = timedelta(seconds=2),
        max_backoff: timedelta = timedelta(minutes=5),
        is_retryable: Callable[[Exception], bool] = default_is_retryable,
        jitter: Callable[[], float] = random.random,
    ) -> None:
        self._queue = queue
        self._registry = registry
        self._owner = owner  # должен быть уникален у каждого экземпляра
        self._poll_interval = poll_interval
        self._lease = lease
        self._base_backoff = base_backoff
        self._max_backoff = max_backoff
        self._is_retryable = is_retryable
        self._jitter = jitter
        self._stop = threading.Event()

    def stop(self) -> None:
        """Просьба остановиться. Безопасно вызывать из обработчика сигнала."""
        self._stop.set()

    def run(self) -> None:
        logger.info("worker %s started", self._owner)
        while not self._stop.is_set():
            try:
                worked = self.run_once()
            except Exception:
                # Сбой самой очереди (например, БД недоступна): процесс
                # не должен падать, просто ждём и пробуем снова.
                logger.exception("queue error, retrying")
                worked = False
            if not worked:
                # wait вместо sleep: просыпается сразу после stop()
                self._stop.wait(self._poll_interval)
        logger.info("worker %s stopped", self._owner)

    def run_once(self) -> bool:
        """Взять и выполнить одно задание. False, если брать было нечего."""
        task = self._queue.claim(self._owner, self._lease)
        if task is None:
            return False

        handler = self._registry.get(task.kind)
        if handler is None:
            logger.error("task %s: unknown kind %r", task.id, task.kind)
            self._queue.fail(task.id, self._owner, f"unknown kind: {task.kind}", None)
            return True

        logger.info(
            "task %s (%s): attempt %d/%d",
            task.id,
            task.kind,
            task.attempts,
            task.max_attempts,
        )
        done = threading.Event()
        heartbeat = threading.Thread(
            target=self._heartbeat, args=(task, done), daemon=True
        )
        heartbeat.start()
        try:
            handler(task, self._stop)
        except Interrupted:
            logger.info("task %s: interrupted, released", task.id)
            self._queue.release(task.id, self._owner)
        except Exception as exc:
            self._handle_failure(task, exc)
        else:
            self._queue.complete(task.id, self._owner)
            logger.info("task %s: done", task.id)
        finally:
            done.set()
            heartbeat.join()
        return True

    def _handle_failure(self, task: Task, exc: Exception) -> None:
        message = f"{type(exc).__name__}: {exc}"[:_MAX_ERROR_LEN]
        retry = self._is_retryable(exc) and task.attempts < task.max_attempts
        if retry:
            delay = self._backoff(task.attempts)
            logger.warning("task %s: %s, retry in %s", task.id, message, delay)
            self._queue.fail(task.id, self._owner, message, delay)
        else:
            logger.error("task %s: %s, giving up", task.id, message, exc_info=exc)
            self._queue.fail(task.id, self._owner, message, None)

    def _backoff(self, attempts: int) -> timedelta:
        """Экспоненциальная пауза с потолком и случайным разбросом."""
        delay = min(self._base_backoff * 2 ** (attempts - 1), self._max_backoff)
        return delay * (1 + self._jitter())

    def _heartbeat(self, task: Task, done: threading.Event) -> None:
        """Продлевает аренду, пока задание выполняется."""
        interval = self._lease.total_seconds() / 3
        while not done.wait(interval):
            try:
                if not self._queue.extend(task.id, self._owner, self._lease):
                    logger.warning("task %s: lease lost", task.id)
                    return
            except Exception:
                # Кратковременный сбой очереди: запас в две трети срока
                # позволяет пережить пропуск продления, пробуем ещё раз.
                logger.exception("task %s: heartbeat failed", task.id)
