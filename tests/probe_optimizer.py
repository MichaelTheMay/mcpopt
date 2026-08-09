"""Smoke test synthesis end-to-end and write the eval set for the baseline step.

Run this once with a cheap config (experiments/dev.yaml) to verify that:
1. Eval synthesis works end-to-end against a real server
2. The eval set composition is sane (flag rate, Tier-C share)
3. The output lands in evals/dev.jsonl, ready for `mcpopt baseline`

If it passes, run the baseline; if the baseline lands in [55%, 85%], the
optimization loop is worth pointing at real experiments.

Usage:
    uv run python tests/probe_optimizer.py <server> [config.yaml] [out.jsonl]

Example (filesystem is the plan's designated dev server — no credentials needed,
Tier-A harvest works, and it never appears in headline results):
    mkdir -p /tmp/sandbox
    uv run python tests/probe_optimizer.py \\
        "npx:@modelcontextprotocol/server-filesystem /tmp/sandbox" experiments/dev.yaml

Synthesis always makes LLM calls, so even the smoke run costs a little; with
grok-3 and the dev config it is well under $1, and the disk cache makes re-runs free.
"""

from __future__ import annotations

import asyncio
import math
import os
import sys
from dataclasses import dataclass, field

from dotenv import load_dotenv

from mcpopt.classify import classify
from mcpopt.client import connect
from mcpopt.config import load_config
from mcpopt.ground import tier_a_harvest
from mcpopt.introspect import normalize_all
from mcpopt.llm import BudgetTracker, DiskCache, litellm_completion
from mcpopt.models import dump_jsonl
from mcpopt.pipeline import synthesize

#: Above this share of LLM-invented argument values the eval set is guessing,
#: not measuring; grounding (Tier A harvest or a seed.yaml) needs fixing first.
TIER_C_CEILING = 0.30


@dataclass
class ProbeResult:
    passed: bool
    total_tasks: int = 0
    flagged_tasks: int = 0
    flag_rate: float = 0.0
    easy_med_hard: tuple[int, int, int] = (0, 0, 0)
    tier_c_count: int = 0
    distractors: int = 0
    confusion: int = 0
    spent_usd: float = 0.0
    messages: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            "",
            "=" * 60,
            "PROBE RESULT",
            "=" * 60,
            f"Status: {'✓ PASSED' if self.passed else '✗ FAILED'}",
            "",
            f"Eval Set ({self.total_tasks} tasks):",
            f"  Easy/Med/Hard: {'/'.join(map(str, self.easy_med_hard))}",
            f"  Flagged: {self.flagged_tasks} ({self.flag_rate * 100:.0f}%)",
            f"  Tier-C (LLM-invented): {self.tier_c_count}",
            f"  Distractors: {self.distractors}",
            f"  Confusion pairs: {self.confusion}",
            f"  API spend: ${self.spent_usd:.2f}",
            "",
            "Messages:",
        ]
        for msg in self.messages:
            lines.append(f"  • {msg}")
        lines.append("=" * 60)
        return "\n".join(lines)


def _require_keys(cfg) -> str | None:
    """Return an error message if any configured provider is missing its key."""
    key_env = {"xai": "XAI_API_KEY", "openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}
    models = (
        cfg.models.backtranslate,
        cfg.models.roundtrip,
        cfg.models.agent,
        cfg.models.classify,
    )
    for provider in {m.split("/")[0] for m in models}:
        env = key_env.get(provider)
        if env and not os.environ.get(env, "").strip():
            return f"{env} is not set (needed for {provider}/* models). Add it to .env."
    return None


async def probe(
    server: str,
    config_path: str = "experiments/dev.yaml",
    out_path: str = "evals/dev.jsonl",
) -> ProbeResult:
    """Run a minimal E2E test: harvest → synthesize → sanity-check → write JSONL."""
    messages: list[str] = []
    budget = None

    try:
        cfg = load_config(config_path)
        messages.append(f"Config: {config_path}")
        messages.append(f"Model: {cfg.models.backtranslate}, budget: ${cfg.budget_usd}")

        key_error = _require_keys(cfg)
        if key_error:
            messages.append(f"✗ {key_error}")
            messages.append("To test offline (no API cost):")
            messages.append(
                "  uv run python tests/probe_optimizer.py "
                "python:tests/fixtures/servers/messy_server.py"
            )
            return ProbeResult(passed=False, messages=messages)

        budget = BudgetTracker(limit_usd=cfg.budget_usd)
        completion = litellm_completion(cache=DiskCache(cfg.cache_dir), budget=budget)

        # Connect, classify, and harvest real values — the same path `mcpopt evals` takes.
        messages.append(f"Server: {server}")
        async with connect(server) as client:
            specs = classify(
                normalize_all(await client.list_tools()),
                completion=completion,
                overrides=cfg.classify_overrides,
                model=cfg.models.classify,
            )
            pool_a = await tier_a_harvest(client, specs, max_calls=cfg.eval.max_harvest_calls)
        tool_names = ", ".join(s.name for s in specs[:3])
        ellipsis = "..." if len(specs) > 3 else ""
        messages.append(f"Tools: {len(specs)} ({tool_names}{ellipsis})")
        if len(pool_a) == 0:
            messages.append(
                "⚠️  Tier-A harvest returned nothing (server may need credentials, "
                "e.g. GITHUB_PERSONAL_ACCESS_TOKEN); expect more Tier-C args"
            )

        # Aim the per-tool call count at cfg.eval.n_tasks total base tasks.
        n_calls = max(1, math.ceil(cfg.eval.n_tasks / max(1, len(specs))))
        messages.append(f"Sampling {n_calls} call(s)/tool for ~{cfg.eval.n_tasks} base tasks")

        print("Synthesizing eval set...", file=sys.stderr)
        result = synthesize(specs, completion, cfg, pool_a=pool_a, n_calls=n_calls)
        tasks = result.tasks
        stats = result.stats()
        total = stats["total"]
        flagged = sum(1 for t in tasks if t.review == "pending")
        flag_rate = flagged / total if total > 0 else 0.0

        # Hard failures — synthesis is broken, stop and fix.
        passed = True
        if total == 0:
            passed = False
            messages.append("✗ Synthesis produced zero tasks")
        sampled = [t for t in tasks if t.source == "sampled"]
        schema_bad = sum(1 for t in sampled if not t.gates.schema_ok)
        if schema_bad:
            passed = False
            messages.append(f"✗ {schema_bad}/{len(sampled)} sampled tasks fail schema validation")
            messages.append("   (A schema failure is a synthesis bug: fix the generator)")
        gated = [t for t in tasks if t.source in ("sampled", "confusion")]
        rt_rate = sum(1 for t in gated if t.gates.roundtrip) / len(gated) if gated else 0.0
        if rt_rate < 0.5:
            passed = False
            messages.append(
                f"✗ Round-trip pass rate {rt_rate * 100:.0f}% < 50%: "
                "the verifier cannot recover these tasks; labels are unreliable"
            )
        else:
            messages.append(f"Round-trip pass rate: {rt_rate * 100:.0f}%")

        # Warnings — review workload indicators, server-dependent, not brokenness.
        if flag_rate > cfg.eval.review_budget:
            flag_pct, budget_pct = flag_rate * 100, cfg.eval.review_budget * 100
            messages.append(f"⚠️  Flag rate {flag_pct:.0f}% exceeds budget {budget_pct:.0f}%")
        if total > 0 and stats["tier_c"] > total * TIER_C_CEILING:
            messages.append(f"⚠️  High Tier-C ({stats['tier_c']}/{total}): LLM-invented args")
            messages.append("   (Provide a seed.yaml to ground more argument values)")

        if total > 0:
            dump_jsonl(tasks, out_path)
            messages.append(f"✓ Wrote {total} tasks to {out_path}")
            messages.append(
                f'Next: uv run mcpopt baseline "{server}" --evals {out_path} -c {config_path}'
            )

        return ProbeResult(
            passed=passed,
            total_tasks=total,
            flagged_tasks=flagged,
            flag_rate=flag_rate,
            easy_med_hard=(stats["easy"], stats["med"], stats["hard"]),
            tier_c_count=stats["tier_c"],
            distractors=stats["distractors"],
            confusion=stats["confusion"],
            spent_usd=budget.spent_usd,
            messages=messages,
        )

    except Exception as e:
        messages.append(f"✗ Error: {type(e).__name__}: {e}")
        spent = budget.spent_usd if budget is not None else 0.0
        return ProbeResult(passed=False, spent_usd=spent, messages=messages)


def main():
    load_dotenv()
    server = sys.argv[1] if len(sys.argv) > 1 else "python:tests/fixtures/servers/messy_server.py"
    config = sys.argv[2] if len(sys.argv) > 2 else "experiments/dev.yaml"
    out = sys.argv[3] if len(sys.argv) > 3 else "evals/dev.jsonl"

    result = asyncio.run(probe(server, config, out))
    print(result.summary())

    if not result.passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
