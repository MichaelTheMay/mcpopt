from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from mcpopt import introspect
from mcpopt.models import ToolSpec

FIXTURE_SERVER_DIR = Path(__file__).parent / "fixtures" / "servers"
MESSY_SERVER = FIXTURE_SERVER_DIR / "messy_server.py"


@pytest.fixture(scope="session")
def messy_target() -> str:
    return f"python:{MESSY_SERVER}"


@pytest.fixture(scope="session")
def messy_raw_tools() -> list[dict]:
    """Raw tool dicts, imported directly so schema tests need no subprocess."""
    import sys

    sys.path.insert(0, str(FIXTURE_SERVER_DIR))
    import messy_server

    return messy_server.TOOLS


@pytest.fixture()
def messy_specs(messy_raw_tools: list[dict]) -> list[ToolSpec]:
    return introspect.normalize_all(messy_raw_tools)


def scripted_completion(responses: list[str]) -> Callable[..., str]:
    """Build an injected completion fn that returns canned responses in order.

    Every LLM-touching module takes a ``completion`` callable so the whole test
    suite runs offline (plan §2.1).
    """
    calls: list[dict] = []
    queue = list(responses)

    def _fn(prompt: str, **kwargs: object) -> str:
        calls.append({"prompt": prompt, **kwargs})
        return queue.pop(0) if queue else ""

    _fn.calls = calls  # type: ignore[attr-defined]
    return _fn
