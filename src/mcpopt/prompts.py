"""Versioned prompt artifacts (plan §3.6).

Prompts are files, not string literals: they are versioned, hashed into every
task's provenance, and cited by the paper. Never inline a prompt elsewhere in
the codebase; add a file here and load it by name.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import cache
from pathlib import Path

PROMPT_DIR = Path(__file__).parent / "prompts"


@dataclass(frozen=True)
class Prompt:
    name: str
    text: str
    sha256: str

    def render(self, **kwargs: object) -> str:
        return self.text.format(**kwargs)


@cache
def load(name: str) -> Prompt:
    """Load a prompt by name, e.g. ``load("backtranslate.v1")``."""
    path = PROMPT_DIR / f"{name}.txt"
    if not path.exists():
        raise FileNotFoundError(f"no prompt artifact named {name!r} in {PROMPT_DIR}")
    text = path.read_text(encoding="utf-8")
    return Prompt(name=name, text=text, sha256=hashlib.sha256(text.encode()).hexdigest())


def available() -> list[str]:
    return sorted(p.stem for p in PROMPT_DIR.glob("*.txt"))


def provenance(*names: str) -> dict[str, str]:
    """Prompt-name -> sha256 map for a TaskRecord's provenance block."""
    return {n: load(n).sha256 for n in names}
