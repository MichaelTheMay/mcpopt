"""End-to-end: synthesis over a real fixture server, and the CLI surface."""

from __future__ import annotations

import json

from typer.testing import CliRunner

from mcpopt.classify import classify
from mcpopt.cli import app
from mcpopt.config import Config
from mcpopt.pipeline import synthesize

runner = CliRunner()

FIXTURE = "python:tests/fixtures/servers/messy_server.py"


class Replay:
    """A completion fn that answers by prompt shape, so the pipeline runs offline."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def __call__(self, prompt: str, **kwargs):
        self.prompts.append(prompt)
        n = kwargs.get("n", 1)

        if "output the single best tool call" in prompt.lower():
            return [json.dumps({"tool": "search_widgets", "args": {"query": "open"}})] * n
        if "simulating a user" in prompt.lower():
            return "show me the open widgets"
        if "discriminate between them" in prompt.lower():
            return "\n".join(f"{i}. boundary request {i}" for i in range(1, 7))
        if "none of these tools can satisfy" in prompt.lower():
            return "\n".join(f"{i}. impossible request {i}" for i in range(1, 6))
        if "invent one plausible" in prompt.lower():
            return "w-001"
        return ""


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #


def test_synthesis_produces_labeled_gated_routed_tasks(messy_specs) -> None:
    classify(messy_specs)
    result = synthesize(messy_specs, Replay(), Config(), n_calls=2)

    assert result.tasks, "the pipeline produced nothing"
    assert all(t.nl_task for t in result.tasks)
    assert all(t.gates.schema_ok is not None for t in result.tasks)
    assert len(result.routings) == len(result.tasks)
    assert all(t.provenance.routing_rule for t in result.tasks)


def test_synthesis_includes_every_task_source(messy_specs) -> None:
    classify(messy_specs)
    result = synthesize(messy_specs, Replay(), Config(), n_calls=2)
    sources = {t.source for t in result.tasks}
    assert {"sampled", "confusion", "distractor"} <= sources


def test_no_description_text_reaches_any_synthesis_prompt(messy_specs) -> None:
    """The firewall, verified across module boundaries rather than per module."""
    classify(messy_specs)
    for spec in messy_specs:
        spec.description = "SENTINELDESCRIPTION"
        for p in spec.params:
            p.description = "SENTINELDESCRIPTION"

    replay = Replay()
    synthesize(messy_specs, replay, Config(), n_calls=2)

    assert replay.prompts, "no prompts were issued"
    leaked = [p for p in replay.prompts if "SENTINELDESCRIPTION" in p]
    assert not leaked, f"{len(leaked)} synthesis prompts carried description text"


def test_stats_describe_the_generated_set(messy_specs) -> None:
    classify(messy_specs)
    stats = synthesize(messy_specs, Replay(), Config(), n_calls=2).stats()
    assert stats["total"] > 0
    assert stats["distractors"] == 5
    assert 0.0 <= stats["flag_rate"] <= 1.0


def test_write_and_destructive_ground_truths_are_flagged_for_review(messy_specs) -> None:
    """R5: a human sees every write task, because none of them can be executed to check."""
    classify(messy_specs)
    result = synthesize(messy_specs, Replay(), Config(), n_calls=2)
    write_tasks = [t for t in result.tasks if t.gt_tool in ("create_widget", "delete_widget")]
    assert write_tasks
    assert all(t.review == "pending" for t in write_tasks)


def test_synthesis_is_seed_reproducible(messy_specs) -> None:
    classify(messy_specs)
    cfg = Config()
    first = [t.id for t in synthesize(messy_specs, Replay(), cfg, n_calls=2).tasks]
    second = [t.id for t in synthesize(messy_specs, Replay(), cfg, n_calls=2).tasks]
    assert first == second


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def test_inspect_prints_a_classified_tool_table() -> None:
    result = runner.invoke(app, ["inspect", FIXTURE])
    assert result.exit_code == 0, result.output
    assert "list_widgets" in result.output and "read" in result.output
    assert "delete_widget" in result.output and "destructive" in result.output
    assert "only read-only tools are ever executed" in result.output


def test_sample_emits_schema_valid_calls_as_jsonl() -> None:
    result = runner.invoke(app, ["sample", FIXTURE, "-n", "3"])
    assert result.exit_code == 0, result.output
    lines = [json.loads(x) for x in result.output.strip().splitlines() if x.startswith("{")]
    assert len(lines) == 15  # 3 per tool x 5 tools
    assert all("tool" in x and "args" in x for x in lines)


def test_sample_is_seed_reproducible() -> None:
    a = runner.invoke(app, ["sample", FIXTURE, "-n", "3", "--seed", "7"]).output
    b = runner.invoke(app, ["sample", FIXTURE, "-n", "3", "--seed", "7"]).output
    assert a == b


def test_the_cli_warns_when_the_verifier_shares_a_provider(tmp_path) -> None:
    cfg = tmp_path / "c.yaml"
    cfg.write_text("models:\n  backtranslate: xai/grok-4\n  roundtrip: xai/grok-3\n")
    result = runner.invoke(app, ["inspect", FIXTURE, "-c", str(cfg)])
    assert "round-trip gate" in result.output or "round-trip gate" in (result.stderr or "")


def test_review_says_so_when_nothing_is_flagged(tmp_path) -> None:
    from mcpopt.models import TaskRecord, dump_jsonl

    p = tmp_path / "e.jsonl"
    dump_jsonl([TaskRecord(id="a", nl_task="t", gt_tool="x", review="auto")], str(p))
    result = runner.invoke(app, ["review", str(p)])
    assert result.exit_code == 0 and "nothing flagged" in result.output


def test_report_exits_nonzero_when_there_is_nothing_to_report(tmp_path) -> None:
    result = runner.invoke(app, ["report", str(tmp_path)])
    assert result.exit_code == 1 and "no reports" in result.output


def test_every_documented_command_exists() -> None:
    """The CLI surface is frozen; these are the commands the README promises."""
    help_text = runner.invoke(app, ["--help"]).output
    for cmd in ("inspect", "sample", "evals", "review", "baseline", "optimize", "eval", "report"):
        assert cmd in help_text, f"{cmd} missing from the CLI"


# --------------------------------------------------------------------------- #
# The ablation flags have to survive the CLI, not just load_config
# --------------------------------------------------------------------------- #


def _optimize_config_seen_by_the_loop(monkeypatch, argv):
    """Run `mcpopt optimize` far enough to capture the config the loop receives."""
    import mcpopt.cli as cli_mod
    from mcpopt.optimize.loop import OptimizeResult

    captured = {}

    def fake_optimize(specs, train_fn, dev_fn, completion, **kwargs):
        captured["config"] = kwargs.get("config")
        return OptimizeResult({}, {}, [], "captured")

    monkeypatch.setattr("mcpopt.optimize.loop.optimize", fake_optimize)
    monkeypatch.setattr(cli_mod, "_completion", lambda cfg: lambda *a, **k: "")
    result = runner.invoke(app, argv)
    return captured.get("config"), result


def test_a_config_alone_switches_off_the_gate(tmp_path, monkeypatch) -> None:
    """E3 must be one committed file plus one command, with no flags."""
    from mcpopt.models import TaskRecord, dump_jsonl

    evals = tmp_path / "e.jsonl"
    dump_jsonl(
        [
            TaskRecord(id=str(i), nl_task="find widgets", gt_tool="search_widgets", review="auto")
            for i in range(10)
        ],
        str(evals),
    )
    cfg = tmp_path / "gate_off.yaml"
    cfg.write_text("optimize:\n  gate_enabled: false\n  mode: single\n")

    config, result = _optimize_config_seen_by_the_loop(
        monkeypatch,
        [
            "optimize",
            FIXTURE,
            "--evals",
            str(evals),
            "-c",
            str(cfg),
            "-o",
            str(tmp_path / "d.json"),
            "--run-dir",
            str(tmp_path / "run"),
        ],
    )
    assert config is not None, result.output
    assert config.gate_enabled is False, "the CLI discarded the config's ablation setting"
    assert config.mode == "single"


def test_an_explicit_flag_still_beats_the_config(tmp_path, monkeypatch) -> None:
    from mcpopt.models import TaskRecord, dump_jsonl

    evals = tmp_path / "e.jsonl"
    dump_jsonl(
        [
            TaskRecord(id=str(i), nl_task="t", gt_tool="search_widgets", review="auto")
            for i in range(10)
        ],
        str(evals),
    )
    cfg = tmp_path / "gate_off.yaml"
    cfg.write_text("optimize:\n  gate_enabled: false\n")

    config, _ = _optimize_config_seen_by_the_loop(
        monkeypatch,
        [
            "optimize",
            FIXTURE,
            "--evals",
            str(evals),
            "-c",
            str(cfg),
            "--gate",
            "-o",
            str(tmp_path / "d.json"),
            "--run-dir",
            str(tmp_path / "run"),
        ],
    )
    assert config is not None and config.gate_enabled is True


def test_the_shipped_ablation_configs_do_what_they_say(tmp_path, monkeypatch) -> None:
    """Guards experiments/e3 and experiments/e4 against silently becoming E1 reruns."""
    from mcpopt.config import load_config

    e3 = load_config("experiments/e3/gate_off.yaml").to_optimize_config()
    e4 = load_config("experiments/e4/single_tool.yaml").to_optimize_config()
    assert e3.gate_enabled is False and e3.mode == "pair"
    assert e4.gate_enabled is True and e4.mode == "single"
    assert load_config("experiments/e5/extended.yaml").to_optimize_config().max_rounds == 12


def test_optimize_creates_missing_output_directories(tmp_path, monkeypatch) -> None:
    """The loop's final write must not crash after a full (paid) run because
    -o pointed into a directory that does not exist yet."""
    from mcpopt.models import TaskRecord, dump_jsonl

    evals = tmp_path / "e.jsonl"
    dump_jsonl(
        [
            TaskRecord(id=str(i), nl_task="find widgets", gt_tool="search_widgets", review="auto")
            for i in range(10)
        ],
        str(evals),
    )
    out = tmp_path / "deep" / "nested" / "optimized.json"
    _, result = _optimize_config_seen_by_the_loop(
        monkeypatch,
        [
            "optimize",
            FIXTURE,
            "--evals",
            str(evals),
            "-o",
            str(out),
            "--run-dir",
            str(tmp_path / "run"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert out.exists()
