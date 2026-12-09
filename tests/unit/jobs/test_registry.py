import pytest

from mnemopg.jobs.registry import HandlerRegistry


def test_registration_resolves_handler_and_rejects_duplicate():
    registry = HandlerRegistry()

    @registry.register("parse")
    def handle(task, stop):
        pass

    assert registry.get("parse") is handle
    assert registry.get("missing") is None
    with pytest.raises(ValueError, match="already registered"):
        registry.add("parse", handle)
    assert registry.get("parse") is handle
