from dataclasses import replace
from threading import Event

import pytest

from mnemopg.jobs.errors import Interrupted, PermanentError, TransientError
from mnemopg.jobs.handlers import build_registry
from mnemopg.jobs.memory_queue import InMemoryQueue


def test_registered_handlers(clock):
    registry = build_registry()
    queue = InMemoryQueue(clock)
    stop = Event()

    noop = queue.enqueue("stub.noop")
    registry.get(noop.kind)(noop, stop)

    flaky = queue.enqueue("stub.flaky", {"fail_times": 2})
    with pytest.raises(TransientError):
        registry.get(flaky.kind)(replace(flaky, attempts=2), stop)
    registry.get(flaky.kind)(replace(flaky, attempts=3), stop)

    broken = queue.enqueue("stub.broken")
    with pytest.raises(PermanentError):
        registry.get(broken.kind)(broken, stop)

    sleep = queue.enqueue("stub.sleep", {"steps": 2, "step_sec": 0})
    registry.get(sleep.kind)(sleep, stop)
    stop.set()
    with pytest.raises(Interrupted):
        registry.get(sleep.kind)(sleep, stop)
