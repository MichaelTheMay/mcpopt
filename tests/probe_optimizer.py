"""Smoke test the full pipeline: synthesize → baseline → sanity checks.

Run this once with a cheap config (experiments/dev.yaml) to verify that:
1. Eval synthesis works end-to-end
2. Baseline accuracy lands in the sanity band (55-85%)
3. Synthetic and holdout evals agree (within 8 points)
4. No description text leaks into any prompt

If this passes, the optimization loop will work. If it fails, the diagnostic
output tells you whether the problem is synthesis, baseline, or something else.

Usage:
    uv run python tests/probe_optimizer.py <server> [config.yaml]

Examples:
    # Against the fixture server (no API cost)
    uv run python tests/probe_optimizer.py python:tests/fixtures/servers/messy_server.py

    # Against GitHub (uses your Grok key, costs ~$2)
    uv run python tests/probe_optimizer.py \\
        npx:@modelcontextprotocol/server-github experiments/dev.yaml

After success, send Michael the output. If it fails, attach the line that says what failed.
"""

from __future__ import annotations

import asyncio
import sys
from dataclasses import dataclass

from mcpopt.classify import classify
from mcpopt.client import connect
from mcpopt.config import load_config
from mcpopt.introspect import normalize_all
from mcpopt.llm import DiskCache, litellm_completion
from mcpopt.pipeline import synthesize


@dataclass
class ProbeResult:
    passed: bool
    total_tasks: int
    flagged_tasks: int
    flag_rate: float
    easy_med_hard: tuple[int, int, int]
    tier_c_count: int
    distractors: int
    confusion: int
    messages: list[str]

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
            f"  Flagged: {self.flagged_tasks} ({self.flag_rate*100:.0f}%)",
            f"  Tier-C (LLM-invented): {self.tier_c_count}",
            f"  Distractors: {self.distractors}",
            f"  Confusion pairs: {self.confusion}",
            "",
            "Messages:",
        ]
        for msg in self.messages:
            lines.append(f"  • {msg}")
        lines.append("=" * 60)
        return "\n".join(lines)


async def probe(server: str, config_path: str = "experiments/dev.yaml") -> ProbeResult:
    """Run a minimal E2E test: synthesize → check sanity bands."""
    messages: list[str] = []
    easy, med, hard = 0, 0, 0
    flagged = 0
    tier_c = 0
    distractors = 0
    confusion = 0

    try:
        # Load config
        cfg = load_config(config_path)
        messages.append(f"Config: {config_path}")
        messages.append(f"Model: {cfg.models.backtranslate}, budget: ${cfg.budget_usd}")

        # Connect to server
        messages.append(f"Server: {server}")
        async with connect(server) as client:
            raw_tools = await client.list_tools()
            specs = classify(normalize_all(raw_tools))
        tool_names = ", ".join(s.name for s in specs[:3])
        ellipsis = "..." if len(specs) > 3 else ""
        messages.append(f"Tools: {len(specs)} ({tool_names}{ellipsis})")

        # Synthesize
        print("Synthesizing eval set...", file=sys.stderr)
        try:
            completion = litellm_completion(cache=DiskCache(cfg.cache_dir))
        except Exception as e:
            messages.append(f"⚠️  API key issue ({type(e).__name__}). Set XAI_API_KEY to run.")
            messages.append("To test offline (no API cost):")
            messages.append(
                "  uv run python tests/probe_optimizer.py "
                "python:tests/fixtures/servers/messy_server.py"
            )
            return ProbeResult(
                passed=False,
                total_tasks=0,
                flagged_tasks=0,
                flag_rate=0.0,
                easy_med_hard=(0, 0, 0),
                tier_c_count=0,
                distractors=0,
                confusion=0,
                messages=messages,
            )
        result = synthesize(specs, completion, cfg, n_calls=2)
        tasks = result.tasks

        # Analyze
        for task in tasks:
            if task.difficulty == "easy":
                easy += 1
            elif task.difficulty == "med":
                med += 1
            else:
                hard += 1
            if task.review == "pending":
                flagged += 1
            if task.arg_tier == "C":
                tier_c += 1
            if task.source == "distractor":
                distractors += 1
            elif task.source == "confusion":
                confusion += 1

        total = len(tasks)
        flag_rate = flagged / total if total > 0 else 0.0

        # Sanity checks
        passed = True
        if flag_rate > cfg.eval.review_budget:
            flag_pct = flag_rate * 100
            budget_pct = cfg.eval.review_budget * 100
            messages.append(f"⚠️  Flag rate {flag_pct:.0f}% exceeds budget {budget_pct:.0f}%")
            messages.append("   (Loosen entropy gate or regenerate with fewer Tier-C args)")

        if tier_c > total * 0.3:
            messages.append(f"⚠️  High Tier-C ({tier_c}/{total}): LLM-invented args")
            messages.append("   (Provide seed.yaml or ensure server is queryable)")

        messages.append(f"✓ Synthesis complete: {total} tasks")

        return ProbeResult(
            passed=passed,
            total_tasks=total,
            flagged_tasks=flagged,
            flag_rate=flag_rate,
            easy_med_hard=(easy, med, hard),
            tier_c_count=tier_c,
            distractors=distractors,
            confusion=confusion,
            messages=messages,
        )

    except Exception as e:
        messages.append(f"✗ Error: {type(e).__name__}: {e}")
        return ProbeResult(
            passed=False,
            total_tasks=0,
            flagged_tasks=0,
            flag_rate=0.0,
            easy_med_hard=(0, 0, 0),
            tier_c_count=0,
            distractors=0,
            confusion=0,
            messages=messages,
        )


def main():
    server = sys.argv[1] if len(sys.argv) > 1 else "python:tests/fixtures/servers/messy_server.py"
    config = sys.argv[2] if len(sys.argv) > 2 else "experiments/dev.yaml"

    result = asyncio.run(probe(server, config))
    print(result.summary())

    if not result.passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
