"""Publish complete JSON snapshots without overwriting an earlier run."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any


def save_report(path: Path, report: dict[str, Any], *, first: bool = False) -> None:
    """Reserve a new report exclusively, then atomically replace our checkpoints."""
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    if first:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            stream.write(payload + "\n")
        return

    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        delete_on_close=False,
    ) as stream:
        stream.write(payload + "\n")
        stream.close()
        Path(stream.name).replace(path)
