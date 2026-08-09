"""The mcpopt CLI (plan §7.1)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import typer
from dotenv import load_dotenv

from . import introspect
from .classify import classify
from .client import connect, fetch_tools
from .config import independence_warning, load_config
from .llm import BudgetTracker, DiskCache, litellm_completion
from .models import dump_jsonl, load_jsonl
from .sampler import sample_calls

# API keys live in a gitignored .env; load it so every command sees them.
load_dotenv()

app = typer.Typer(
    add_completion=False,
    help="Synthesize verifier-gated tool-use evals for any MCP server and optimize "
    "its tool descriptions.",
)


def _echo_warning(message: str) -> None:
    typer.secho(f"warning: {message}", fg=typer.colors.YELLOW, err=True)


def _load(config: str | None):
    cfg = load_config(config)
    warning = independence_warning(cfg)
    if warning:
        _echo_warning(warning)
    return cfg


def _completion(cfg):
    return litellm_completion(
        cache=DiskCache(cfg.cache_dir),
        budget=BudgetTracker(limit_usd=cfg.budget_usd),
        default_model=cfg.models.agent,
    )


def _specs(server: str, cfg, use_llm: bool = False):
    raw = fetch_tools(server)
    specs = introspect.normalize_all(raw)
    return classify(
        specs,
        completion=_completion(cfg) if use_llm else None,
        overrides=cfg.classify_overrides,
        model=cfg.models.classify,
    )


@app.command()
def inspect(
    server: str = typer.Argument(..., help="npx:<pkg>, python:<script>, a command, or an SSE URL"),
    config: str | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Print the server's tools, classified read / write / destructive."""
    cfg = _load(config)
    specs = _specs(server, cfg)

    width = max((len(s.name) for s in specs), default=4) + 2
    typer.echo(f"{'TOOL':<{width}}{'CLASS':<14}{'PARAMS':<8}DESCRIPTION")
    for s in specs:
        desc = (s.description or "(none)").replace("\n", " ")
        if len(desc) > 60:
            desc = desc[:57] + "..."
        colour = {
            "read": typer.colors.GREEN,
            "write": typer.colors.YELLOW,
            "destructive": typer.colors.RED,
        }.get(s.classification.value, typer.colors.WHITE)
        typer.echo(
            f"{s.name:<{width}}"
            + typer.style(f"{s.classification.value:<14}", fg=colour)
            + f"{len(s.params):<8}{desc}"
        )
    typer.echo(f"\n{len(specs)} tools; only read-only tools are ever executed.")


@app.command()
def sample(
    server: str = typer.Argument(...),
    n: int = typer.Option(50, "-n", help="Samples per tool"),
    seed: int = typer.Option(0, "--seed"),
    config: str | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Emit schema-valid sampled tool calls as JSONL."""
    cfg = _load(config)
    specs = _specs(server, cfg)
    for name, args in sample_calls(specs, n_per_tool=n, seed=seed):
        typer.echo(json.dumps({"tool": name, "args": args}))


@app.command()
def evals(
    server: str = typer.Argument(...),
    out: str = typer.Option("evals.jsonl", "-o", "--out"),
    seed_file: str | None = typer.Option(None, "--seed-file", help="Tier-B seed.yaml"),
    review_budget: float | None = typer.Option(None, "--review-budget"),
    n_calls: int = typer.Option(20, "--calls-per-tool"),
    config: str | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Synthesize a verifier-gated eval set for a server."""
    from .ground import load_seed, tier_a_harvest
    from .pipeline import synthesize

    cfg = _load(config)
    if review_budget is not None:
        cfg.eval.review_budget = review_budget

    completion = _completion(cfg)

    async def _run():
        async with connect(server) as client:
            specs = classify(
                introspect.normalize_all(await client.list_tools()),
                completion=completion,
                overrides=cfg.classify_overrides,
                model=cfg.models.classify,
            )
            pool = await tier_a_harvest(client, specs, max_calls=cfg.eval.max_harvest_calls)
            return specs, pool

    specs, pool_a = asyncio.run(_run())
    pool_b = load_seed(seed_file) if seed_file else None

    result = synthesize(specs, completion, cfg, pool_a=pool_a, pool_b=pool_b, n_calls=n_calls)
    dump_jsonl(result.tasks, out)

    stats = result.stats()
    typer.echo(json.dumps(stats, indent=2))
    typer.echo(f"\nwrote {len(result.tasks)} tasks to {out}")
    if stats["flag_rate"] > cfg.eval.review_budget:
        _echo_warning(
            f"flag rate {stats['flag_rate']:.0%} exceeds the {cfg.eval.review_budget:.0%} budget "
            "even at the loosest entropy threshold; review the queue or regenerate"
        )
    typer.echo(f"next: mcpopt review {out}")


@app.command()
def review(
    evals_file: str = typer.Argument(...),
    port: int = typer.Option(8765, "--port"),
    reviewer: str = typer.Option("local", "--reviewer", help="Recorded on every decision"),
) -> None:
    """Open the local review queue for flagged items."""
    from .review.app import pending_items, serve

    records = load_jsonl(evals_file)
    pending = pending_items(records)
    if not pending:
        typer.echo("nothing flagged for review")
        raise typer.Exit()
    typer.echo(f"{len(pending)} flagged of {len(records)} -> http://127.0.0.1:{port}")
    serve(evals_file, port=port, reviewer=reviewer)


@app.command()
def baseline(
    server: str = typer.Argument(...),
    evals_file: str = typer.Option(..., "--evals"),
    model: str | None = typer.Option(None, "--model"),
    out: str = typer.Option("runs/baseline", "-o", "--out"),
    config: str | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Measure the current descriptions. The number every delta is relative to."""
    _run_eval(server, evals_file, None, model, out, config, label="baseline")


@app.command("eval")
def eval_cmd(
    server: str = typer.Argument(...),
    evals_file: str = typer.Option(..., "--evals"),
    descriptions: str = typer.Option(..., "--descriptions"),
    model: str | None = typer.Option(None, "--model"),
    out: str = typer.Option("runs/eval", "-o", "--out"),
    config: str | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Apply a description set and measure it. This is the E2 transfer command."""
    _run_eval(server, evals_file, descriptions, model, out, config, label="eval")


def _run_eval(server, evals_file, descriptions, model, out, config, label):
    from .harness import run_eval
    from .metrics import compute, filter_headline
    from .report import ConditionResult, markdown_report, write_report

    cfg = _load(config)
    completion = _completion(cfg)
    tasks = [t for t in load_jsonl(evals_file) if t.review != "rejected"]
    desc = json.loads(Path(descriptions).read_text()) if descriptions else None

    async def _run():
        async with connect(server) as client:
            specs = classify(
                introspect.normalize_all(await client.list_tools()),
                overrides=cfg.classify_overrides,
            )
            return await run_eval(
                tasks, specs, completion, desc, client, model=model or cfg.models.agent
            )

    result = asyncio.run(_run())
    headline = compute(filter_headline(result.outcomes))

    written = write_report(
        Path(out) / "report.md",
        markdown_report(
            f"{label}: {server}",
            [ConditionResult(label, "synthetic-test", headline)],
            notes=[f"model: {model or cfg.models.agent}", f"tasks: {len(tasks)}"],
        ),
    )
    typer.echo(json.dumps(headline.as_dict(), indent=2))
    typer.echo(f"\nwrote {', '.join(str(p) for p in written)}")


@app.command()
def optimize(
    server: str = typer.Argument(...),
    evals_file: str = typer.Option(..., "--evals"),
    rounds: int | None = typer.Option(None, "--rounds"),
    out: str = typer.Option("descriptions.json", "-o", "--out"),
    run_dir: str = typer.Option("runs/optimize", "--run-dir"),
    gate: bool | None = typer.Option(
        None, "--gate/--no-gate", help="--no-gate is the E3 ablation; defaults to the config"
    ),
    mode: str | None = typer.Option(
        None, "--mode", help="pair or single; single is the E4 ablation; defaults to the config"
    ),
    config: str | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Optimize tool descriptions against an eval set."""
    from .harness import run_eval
    from .optimize.loop import optimize as run_optimize
    from .optimize.split import split_synthetic
    from .report import (
        description_diff,
        length_pressure,
        markdown_report,
        write_log_jsonl,
        write_report,
    )

    cfg = _load(config)
    if rounds is not None:
        cfg.optimize.max_rounds = rounds
    # Only override what was actually passed. Assigning unconditionally would
    # silently discard the ablation settings in experiments/e3 and experiments/e4,
    # so an E3 run would look like E3 and behave like E1.
    if gate is not None:
        cfg.optimize.gate_enabled = gate
    if mode is not None:
        cfg.optimize.mode = mode
    if not cfg.optimize.gate_enabled:
        _echo_warning("acceptance gate disabled: this is the E3 ablation, not a production run")

    completion = _completion(cfg)
    tasks = [t for t in load_jsonl(evals_file) if t.review != "rejected" and t.source != "holdout"]
    train, dev = split_synthetic(tasks, seed=cfg.eval.seed)
    typer.echo(f"opt-train {len(train)}, opt-dev {len(dev)}")

    specs = _specs(server, cfg)

    def _eval_fn(task_set):
        def _run(desc):
            # A client is connected per evaluation so read-only tools actually
            # execute. Without one, every task ends after a single turn,
            # calls-to-completion is pinned at 1.0, and the gate silently drops
            # from four metrics to three. Write and destructive tools stay
            # dry-run either way, gated by is_executable.
            async def _go():
                async with connect(server) as client:
                    return await run_eval(
                        task_set, specs, completion, desc, client, model=cfg.models.agent
                    )

            return asyncio.run(_go()).outcomes

        return _run

    result = run_optimize(
        specs,
        _eval_fn(train),
        _eval_fn(dev),
        completion,
        config=cfg.to_optimize_config(),
    )

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result.descriptions, indent=2), encoding="utf-8")
    write_log_jsonl(Path(run_dir) / "candidates.jsonl", result.log_rows())

    diffs = description_diff(result.baseline_descriptions, result.descriptions)
    gain = (result.curve[-1] - result.curve[0]) if len(result.curve) > 1 else 0.0
    written = write_report(
        Path(run_dir) / "report.md",
        markdown_report(
            f"optimize: {server}",
            [],
            diffs=diffs,
            log_rows=result.log_rows(),
            length=length_pressure(result.baseline_descriptions, result.descriptions, gain),
            notes=[
                f"stopped: {result.stopped_because}",
                f"rounds: {len(result.rounds)}",
                f"opt-dev curve: {[round(c, 1) for c in result.curve]}",
                "opt-dev numbers are the gate's training signal and never go in the paper",
            ],
        ),
    )

    typer.echo(f"changed {len(diffs)} descriptions; {result.stopped_because}")
    typer.echo(f"wrote {out}, {', '.join(str(p) for p in written)}")
    typer.echo(f"next: mcpopt eval {server} --evals {evals_file} --descriptions {out}")


@app.command()
def report(
    run_dir: str = typer.Argument("runs/"),
) -> None:
    """List the reports under a run directory."""
    root = Path(run_dir)
    found = sorted(root.rglob("report.md"))
    if not found:
        typer.echo(f"no reports under {root}")
        raise typer.Exit(1)
    for p in found:
        typer.echo(f"{p}  ({p.stat().st_size} bytes, html: {p.with_suffix('.html').exists()})")


if __name__ == "__main__":  # pragma: no cover
    app()
