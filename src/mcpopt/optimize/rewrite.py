"""Candidate description rewriting (plan §5.2).

Pair-wise is the default: for a (wanted, chosen) confusion cluster, both
descriptions are rewritten in one prompt so they mutually disambiguate. Rewriting
one side alone tends to produce a description that is clearer in isolation and no
easier to tell apart from its neighbor.

Single-tool mode exists behind a flag purely so E4 can ablate it.

**Constraints are validators, not prompt text.** The prompt asks for a token cap
and no invented capabilities; ``validate_candidate`` enforces both and rejects
anything that does not comply. A constraint that lives only in a prompt is a
suggestion.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..llm import CompletionFn, first_text, parse_json_response
from ..metrics import estimate_tokens
from ..models import ToolSpec
from ..prompts import load as load_prompt

DESC_TOKEN_CAP = 120
BLOCK_TOKEN_CAP = 1800
CANDIDATES_PER_ROUND = 3
REWRITE_TEMPERATURE = 0.8

#: Words in a rewrite that look like a parameter reference. Anything matching
#: that is not in the schema is an invented capability.
_PARAM_MENTION = re.compile(r"`([a-z_][a-z0-9_]*)`|\b([a-z]+_[a-z_]+)\b")


@dataclass(frozen=True)
class Violation:
    kind: str
    detail: str


@dataclass
class Candidate:
    """One proposed description set, with the cluster and round that produced it."""

    descriptions: dict[str, str]
    cluster_label: str
    mode: str  # "pair" | "single"
    round_index: int
    index: int = 0
    violations: list[Violation] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return not self.violations

    @property
    def tools(self) -> list[str]:
        return sorted(self.descriptions)


def schema_param_names(spec: ToolSpec) -> set[str]:
    """Every parameter name a description may legitimately mention, nested included."""
    names: set[str] = set()

    def walk(params: Sequence[Any]) -> None:
        for p in params:
            names.add(p.name)
            walk(p.children)

    walk(spec.params)
    return names


def validate_candidate(
    spec: ToolSpec, new_description: str, known_names: Iterable[str] = ()
) -> list[Violation]:
    """Enforce the §5.2.3 constraints in code.

    Four checks: the description is non-empty, fits the token cap, does not
    rename a parameter the schema declares, and does not reference a parameter
    the schema does not have. ``known_names`` are identifiers a description may
    legitimately mention beyond its own parameters — above all the server's
    tool names, because a pair-wise rewrite is *required* to say "use X
    instead of Y" and must not be rejected for naming its sibling.
    """
    violations: list[Violation] = []
    text = new_description.strip()

    if not text:
        violations.append(Violation("empty", "rewrite produced no text"))
        return violations

    tokens = estimate_tokens(text)
    if tokens > DESC_TOKEN_CAP:
        violations.append(
            Violation("too_long", f"{tokens} tokens exceeds the {DESC_TOKEN_CAP} cap")
        )

    declared = schema_param_names(spec) | {n.lower() for n in known_names}
    mentioned = {m for group in _PARAM_MENTION.findall(text.lower()) for m in group if m}
    invented = {m for m in mentioned if m not in declared and "_" in m}
    if invented:
        violations.append(
            Violation(
                "invented_capability",
                f"references parameters absent from the schema: {sorted(invented)}",
            )
        )

    return violations


def validate_block(
    specs: Sequence[ToolSpec], descriptions: Mapping[str, str], cap: int = BLOCK_TOKEN_CAP
) -> list[Violation]:
    """The whole tool block has a budget too; individually-legal rewrites can still bust it."""
    from ..harness import tool_block_tokens

    total = tool_block_tokens(specs, descriptions)
    if total > cap:
        return [Violation("block_too_long", f"{total} tokens exceeds the {cap} block cap")]
    return []


def validate(
    specs: Sequence[ToolSpec], candidate: Candidate, block_cap: int = BLOCK_TOKEN_CAP
) -> Candidate:
    """Run every constraint over a candidate and record what it broke."""
    by_name = {s.name: s for s in specs}
    violations: list[Violation] = []
    for name, text in candidate.descriptions.items():
        spec = by_name.get(name)
        if spec is None:
            violations.append(Violation("unknown_tool", f"{name} is not a tool on this server"))
            continue
        violations.extend(validate_candidate(spec, text, known_names=by_name.keys()))

    merged = {s.name: candidate.descriptions.get(s.name, s.description) for s in specs}
    violations.extend(validate_block(specs, merged, block_cap))

    candidate.violations = violations
    return candidate


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #


def _spec_summary(spec: ToolSpec) -> str:
    params = ", ".join(
        f"{p.name}{'' if p.required else '?'}:{p.type}"
        + (f"({'|'.join(str(e) for e in p.enum)})" if p.enum else "")
        for p in spec.params
    )
    return f"{spec.name}({params})"


def build_pair_prompt(
    spec_a: ToolSpec,
    spec_b: ToolSpec,
    desc_a: str,
    desc_b: str,
    failures: Sequence[str],
    successes: Sequence[str],
    desc_token_cap: int = DESC_TOKEN_CAP,
) -> str:
    return load_prompt("rewrite_pair.v1").render(
        spec_a=_spec_summary(spec_a),
        spec_b=_spec_summary(spec_b),
        desc_a=desc_a,
        desc_b=desc_b,
        failures="\n".join(failures) or "none recorded",
        successes="\n".join(successes) or "none recorded",
        desc_token_cap=desc_token_cap,
    )


def build_single_prompt(
    spec: ToolSpec,
    desc: str,
    failures: Sequence[str],
    successes: Sequence[str],
    desc_token_cap: int = DESC_TOKEN_CAP,
) -> str:
    return load_prompt("rewrite_single.v1").render(
        spec=_spec_summary(spec),
        desc=desc,
        failures="\n".join(failures) or "none recorded",
        successes="\n".join(successes) or "none recorded",
        desc_token_cap=desc_token_cap,
    )


def propose(
    cluster: Any,
    specs: Sequence[ToolSpec],
    descriptions: Mapping[str, str],
    completion: CompletionFn,
    successes: Mapping[str, Sequence[str]] | None = None,
    n: int = CANDIDATES_PER_ROUND,
    mode: str = "pair",
    round_index: int = 0,
    model: str | None = None,
    desc_token_cap: int = DESC_TOKEN_CAP,
    block_cap: int = BLOCK_TOKEN_CAP,
) -> list[Candidate]:
    """Generate and validate candidate rewrites for one cluster.

    Invalid candidates are returned rather than dropped: the gate log records
    every proposal and why it failed, which is what the paper's edit-taxonomy
    table is built from.
    """
    by_name = {s.name: s for s in specs}
    tools = [t for t in cluster.tools if t in by_name]
    if not tools:
        return []

    successes = successes or {}
    failures = cluster.transcripts(5)
    use_pair = mode == "pair" and cluster.kind == "selection" and len(tools) >= 2

    if use_pair:
        a, b = by_name[tools[0]], by_name[tools[1]]
        prompt = build_pair_prompt(
            a,
            b,
            descriptions.get(a.name, a.description),
            descriptions.get(b.name, b.description),
            failures,
            list(successes.get(a.name, [])) + list(successes.get(b.name, [])),
            desc_token_cap,
        )
    else:
        spec = by_name[tools[0]]
        prompt = build_single_prompt(
            spec,
            descriptions.get(spec.name, spec.description),
            failures,
            successes.get(spec.name, []),
            desc_token_cap,
        )

    kwargs: dict[str, Any] = {"temperature": REWRITE_TEMPERATURE, "n": n}
    if model:
        kwargs["model"] = model
    raw = completion(prompt, **kwargs)
    samples = raw if isinstance(raw, list) else [raw]

    candidates: list[Candidate] = []
    for i, sample in enumerate(samples[:n]):
        parsed = _parse_rewrite(sample, tools, use_pair)
        if parsed is None:
            continue
        candidates.append(
            validate(
                specs,
                Candidate(
                    descriptions=parsed,
                    cluster_label=cluster.label(),
                    mode="pair" if use_pair else "single",
                    round_index=round_index,
                    index=i,
                ),
                block_cap,
            )
        )
    return candidates


def _parse_rewrite(text: str, tools: Sequence[str], use_pair: bool) -> dict[str, str] | None:
    try:
        obj = parse_json_response(first_text(text))
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    if use_pair:
        a, b = obj.get("a"), obj.get("b")
        if not isinstance(a, str) or not isinstance(b, str):
            return None
        return {tools[0]: a.strip(), tools[1]: b.strip()}
    desc = obj.get("description")
    if not isinstance(desc, str):
        return None
    return {tools[0]: desc.strip()}


def apply_candidate(descriptions: Mapping[str, str], candidate: Candidate) -> dict[str, str]:
    """A new description set with the candidate merged in. Never mutates the input."""
    return {**descriptions, **candidate.descriptions}
