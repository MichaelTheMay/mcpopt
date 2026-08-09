"""Eval-item quality gates and review routing (plan §3.4, §3.5).

Not to be confused with ``optimize/accept.py``. This module decides whether a
*synthesized eval item* deserves to exist. That one decides whether a *candidate
rewrite* earns its place.

Four gates run per item:

1. Round-trip: a different model family recovers (tool, args) from the task text.
2. Entropy: recovery at k=5, T=0.8; a wide distribution over tools means the task
   is genuinely ambiguous, not that the model is bad.
3. Difficulty binning: pass-at-5 sorts items into easy / medium / hard.
4. Schema validation on gt_args. A failure here is a synthesis bug; fix the
   generator, never hand-patch the item.

Then the R1-R7 routing table sends each item to auto-accept, human review, or
regeneration, and records which rule fired.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from jsonschema import Draft7Validator

from .llm import CompletionFn, parse_json_response
from .metrics import args_match, args_stated_match
from .models import Classification, GateResults, TaskRecord, ToolSpec, ToolSpecNoDesc
from .prompts import load as load_prompt

ENTROPY_FLAG_BITS = 0.7
ROUNDTRIP_K = 5
ROUNDTRIP_TEMPERATURE = 0.8

MIN_TASK_WORDS = 3
MAX_TASK_WORDS = 80


# --------------------------------------------------------------------------- #
# Gate 1 and 2: round-trip recovery and entropy
# --------------------------------------------------------------------------- #


@dataclass
class RoundTripResult:
    recovered_tools: list[str | None]
    recovered_args: list[dict[str, Any]]
    tool_passes: int
    args_passes: int
    entropy_bits: float

    k: int = ROUNDTRIP_K

    @property
    def passed(self) -> bool:
        """Pass means the majority sample recovered both the tool and the args.

        Compares against the k actually used, not the module default: calling
        with k=3 must still mean a majority, not unanimity.
        """
        return self.tool_passes > self.k // 2 and self.args_passes > 0

    @property
    def pass_at_k(self) -> int:
        return self.tool_passes


def tool_entropy(choices: Sequence[str | None]) -> float:
    """Shannon entropy in bits over the tools the recovery model chose.

    Measures ambiguity of the *task*, not incompetence of the model: five samples
    landing on five different tools means the phrasing does not determine an answer.
    """
    if not choices:
        return 0.0
    counts = Counter(choices)
    n = len(choices)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def arg_mode(task: TaskRecord) -> str:
    """How strictly the round-trip gate should compare recovered arguments.

    ``exact``  — all-args-stated cells: the verifier must recover every argument.
    ``stated`` — one-arg-implicit cells: the NL text deliberately omits one
                 argument, so the verifier cannot recover it. Requiring exact
                 match would auto-fail half the generation matrix by design.
    ``none``   — confusion tasks carry empty gt_args by construction (they test
                 selection, not arguments); only tool recovery counts.
    """
    if task.source == "confusion":
        return "none"
    if (task.register_style or "").endswith("one_arg_implicit"):
        return "stated"
    return "exact"


def roundtrip(
    task: TaskRecord,
    specs_no_desc: Sequence[ToolSpecNoDesc],
    completion: CompletionFn,
    model: str | None = None,
    k: int = ROUNDTRIP_K,
    temperature: float = ROUNDTRIP_TEMPERATURE,
) -> RoundTripResult:
    """Recover (tool, args) from the task text alone, k times.

    Takes ToolSpecNoDesc: the recovery model sees schemas, never descriptions.
    A gate that reads the optimization target is not a verifier.
    """
    prompt = load_prompt("roundtrip.v1").render(
        schemas_no_desc=_schemas_json(specs_no_desc),
        nl_task=task.nl_task,
    )
    kwargs: dict[str, Any] = {"temperature": temperature, "n": k}
    if model:
        kwargs["model"] = model
    raw = completion(prompt, **kwargs)
    samples = raw if isinstance(raw, list) else [raw]

    tools: list[str | None] = []
    args_list: list[dict[str, Any]] = []
    for s in samples:
        tool, args = _parse_call(s)
        tools.append(tool)
        args_list.append(args)

    mode = arg_mode(task)
    match_fn = {
        "exact": args_match,
        "stated": args_stated_match,
        "none": lambda _e, _a: True,
    }[mode]
    tool_passes = sum(1 for t in tools if t == task.gt_tool)
    args_passes = sum(
        1
        for t, a in zip(tools, args_list, strict=True)
        if t == task.gt_tool and match_fn(task.gt_args, a)
    )
    return RoundTripResult(
        recovered_tools=tools,
        recovered_args=args_list,
        tool_passes=tool_passes,
        args_passes=args_passes,
        entropy_bits=tool_entropy(tools),
        k=k,
    )


def _parse_call(text: str) -> tuple[str | None, dict[str, Any]]:
    try:
        obj = parse_json_response(text)
    except ValueError:
        return None, {}
    if not isinstance(obj, dict):
        return None, {}
    return obj.get("tool"), obj.get("args") or {}


def _schemas_json(specs: Sequence[ToolSpecNoDesc]) -> str:
    import json

    return json.dumps([s.model_dump() for s in specs], default=str)


# --------------------------------------------------------------------------- #
# Gate 3: difficulty binning
# --------------------------------------------------------------------------- #


def bin_difficulty(pass_at_k: int, k: int = ROUNDTRIP_K) -> str:
    """5/5 easy, 3-4 medium, <=2 hard (plan §3.4).

    Bins are scaled to k so a cheaper k=3 gate still sorts sensibly rather than
    calling everything hard.
    """
    if pass_at_k >= k:
        return "easy"
    if pass_at_k >= math.ceil(0.6 * k):
        return "med"
    return "hard"


# --------------------------------------------------------------------------- #
# Gate 4: schema validation
# --------------------------------------------------------------------------- #


def schema_ok(task: TaskRecord, spec: ToolSpec | None) -> bool:
    """Validate gt_args against the tool's own schema.

    A failure is a synthesis bug. Fix the generator; never hand-patch the item.
    """
    if task.gt_tool is None:
        return True  # distractors have no ground-truth call to validate
    if task.source == "confusion":
        return True  # empty gt_args by construction: these test selection only
    if spec is None or not spec.raw_schema:
        return True
    return Draft7Validator(spec.raw_schema).is_valid(task.gt_args)


# --------------------------------------------------------------------------- #
# Task well-formedness (feeds R2 vs R6)
# --------------------------------------------------------------------------- #


def is_well_formed(text: str) -> bool:
    """Length and grammar heuristics that separate 'hard task' from 'broken generation'.

    A round-trip failure on a well-formed task is interesting and goes to review.
    A round-trip failure on a malformed one is a generation bug: regenerate the cell.
    """
    words = text.split()
    if not (MIN_TASK_WORDS <= len(words) <= MAX_TASK_WORDS):
        return False
    if not any(c.isalpha() for c in text):
        return False
    # A generation that echoed its own instructions is not a user request.
    lowered = text.lower()
    return not any(t in lowered for t in ("as an ai", "{", "}", "schema:", "register:"))


# --------------------------------------------------------------------------- #
# The R1-R7 routing table (plan §3.5)
# --------------------------------------------------------------------------- #

AUTO_ACCEPT = "auto_accept"
HUMAN_REVIEW = "human_review"
REGENERATE = "regenerate"
HUMAN_AUTHOR = "human_author"


@dataclass(frozen=True)
class Rule:
    id: str
    trigger: str
    destination: str
    expected_volume: str


ROUTING_TABLE: tuple[Rule, ...] = (
    Rule("R1", "round-trip pass + entropy <= threshold + Tier A/B args + read-only tool",
         AUTO_ACCEPT, "70-85%"),
    Rule("R2", "round-trip fail + task well-formed", HUMAN_REVIEW, "5-10%"),
    Rule("R3", "entropy > threshold (genuinely ambiguous phrasing)", HUMAN_REVIEW, "3-7%"),
    Rule("R4", "any Tier-C (synthetic) argument value", HUMAN_REVIEW, "2-5%"),
    Rule("R5", "gt_tool classified write/destructive", HUMAN_REVIEW, "varies/server"),
    Rule("R6", "round-trip fail + malformed task", REGENERATE, "2-5%"),
    Rule("R7", "confusion pair with zero clean discriminating tasks", HUMAN_AUTHOR, "rare"),
)  # fmt: skip

RULES_BY_ID = {r.id: r for r in ROUTING_TABLE}


@dataclass
class Routing:
    rule: str
    destination: str
    reason: str


def route(
    task: TaskRecord,
    spec: ToolSpec | None,
    entropy_flag_bits: float = ENTROPY_FLAG_BITS,
) -> Routing:
    """Apply R1-R7 in precedence order and record which rule fired.

    Precedence is not arbitrary. R6 (malformed) precedes R2 (well-formed) because
    they are the two halves of the same trigger. Safety and provenance rules (R4,
    R5) precede R1 so a Tier-C argument or a write tool can never auto-accept,
    however clean its round-trip looked.
    """
    rt_pass = bool(task.gates.roundtrip)
    entropy = task.gates.entropy or 0.0

    if task.gates.schema_ok is False:
        return Routing("R6", REGENERATE, "gt_args failed schema validation: synthesis bug")

    if not rt_pass:
        if is_well_formed(task.nl_task):
            return Routing("R2", HUMAN_REVIEW, "round-trip failed on a well-formed task")
        return Routing("R6", REGENERATE, "round-trip failed on a malformed task")

    if task.arg_tier == "C":
        return Routing("R4", HUMAN_REVIEW, "contains a synthetic (Tier-C) argument value")

    if spec is not None and spec.classification in (
        Classification.WRITE,
        Classification.DESTRUCTIVE,
    ):
        return Routing("R5", HUMAN_REVIEW, f"ground-truth tool is {spec.classification.value}")

    if entropy > entropy_flag_bits:
        return Routing("R3", HUMAN_REVIEW, f"entropy {entropy:.2f} bits exceeds threshold")

    return Routing("R1", AUTO_ACCEPT, "clean round-trip, grounded args, read-only tool")


def route_all(
    tasks: Sequence[TaskRecord],
    specs: Sequence[ToolSpec],
    entropy_flag_bits: float = ENTROPY_FLAG_BITS,
) -> list[Routing]:
    by_name = {s.name: s for s in specs}
    routings = []
    for t in tasks:
        r = route(t, by_name.get(t.gt_tool or ""), entropy_flag_bits)
        t.provenance.routing_rule = r.rule
        t.review = "auto" if r.destination == AUTO_ACCEPT else "pending"
        routings.append(r)
    return routings


def review_fraction(routings: Sequence[Routing]) -> float:
    """Share of items needing a human. The number ``--review-budget`` constrains."""
    if not routings:
        return 0.0
    needs_human = sum(1 for r in routings if r.destination in (HUMAN_REVIEW, HUMAN_AUTHOR))
    return needs_human / len(routings)


def fit_review_budget(
    tasks: Sequence[TaskRecord],
    specs: Sequence[ToolSpec],
    budget: float = 0.20,
    start_bits: float = ENTROPY_FLAG_BITS,
    step: float = 0.1,
    max_bits: float = 2.0,
) -> tuple[list[Routing], float]:
    """Loosen the entropy threshold until the flagged fraction fits the budget.

    Only the entropy gate moves. The safety rules (R4 Tier-C, R5 write tools) and
    the correctness rules (R2/R6 round-trip) are not negotiable against a budget;
    trading those away would buy a smaller review queue with a worse eval set.
    """
    bits = start_bits
    routings = route_all(tasks, specs, bits)
    while review_fraction(routings) > budget and bits < max_bits:
        bits += step
        routings = route_all(tasks, specs, bits)
    return routings, bits


# --------------------------------------------------------------------------- #
# Driving all four gates over one item
# --------------------------------------------------------------------------- #


def apply_gates(
    task: TaskRecord,
    spec: ToolSpec | None,
    specs_no_desc: Sequence[ToolSpecNoDesc],
    completion: CompletionFn,
    model: str | None = None,
    k: int = ROUNDTRIP_K,
) -> TaskRecord:
    """Run every gate over one task and write the results onto it."""
    rt = roundtrip(task, specs_no_desc, completion, model=model, k=k)
    task.gates = GateResults(
        roundtrip=rt.passed,
        entropy=rt.entropy_bits,
        schema_ok=schema_ok(task, spec),
    )
    if task.source != "confusion":
        # Boundary tasks are hard by construction (plan §3.3); measured binning
        # would silently relabel them from the verifier's pass rate.
        task.difficulty = bin_difficulty(rt.pass_at_k, k=k)  # type: ignore[assignment]
    return task
