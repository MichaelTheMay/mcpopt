# mcpopt

**Tool descriptions are an unoptimized prompt surface.**

`mcpopt` (a) synthesizes a labeled tool-use eval set for any MCP server with minimal human
review, and (b) uses that eval set to automatically rewrite tool descriptions, with measured,
transferable gains.

MIT licensed. Works against any MCP server over stdio or SSE.

## Quickstart (60 seconds)

```bash
pipx install mcpopt          # or: uv tool install mcpopt

# 1. See what the server exposes, classified read/write/destructive
mcpopt inspect npx:@modelcontextprotocol/server-filesystem /tmp/sandbox

# 2. Synthesize a verifier-gated eval set (<=20% routed to human review)
mcpopt evals npx:@modelcontextprotocol/server-github -o evals/github.jsonl

# 3. Review whatever got flagged (keyboard-only: A accept, E edit, R reject)
mcpopt review evals/github.jsonl

# 4. Measure the current descriptions, then optimize them
mcpopt baseline npx:@modelcontextprotocol/server-github --evals evals/github.jsonl
mcpopt optimize npx:@modelcontextprotocol/server-github --evals evals/github.jsonl \
  --rounds 8 -o descriptions.json

# 5. Apply the optimized descriptions and re-measure, on any model
mcpopt eval npx:@modelcontextprotocol/server-github --descriptions descriptions.json --model gpt-4o
mcpopt report runs/          # list the reports written so far
```

## How it works

Two lanes, separated by a firewall.

**Synthesis lane.** Pull tool schemas, classify each tool read/write/destructive, sample valid
argument sets, ground those arguments in real values (Tier A: harvested from read-only calls;
Tier B: a user seed file; Tier C: synthetic, always flagged), then back-translate each
ground-truth call into the natural-language request that would produce it. Confusion-pair mining
adds boundary tasks between similar tools, plus distractors no tool can satisfy. Quality gates
(round-trip recovery by a different model family, entropy-based ambiguity detection, schema
validation, difficulty binning) route each item to auto-accept, human review, or regeneration.

**Optimization lane.** Run an agent against the eval set, cluster the failures by signature,
rewrite confused description *pairs* so they mutually disambiguate, and accept a rewrite only if
it clears a measured gate on a held-out dev split. Rounds continue until acceptance plateaus.

**The firewall.** Eval tasks are never generated from tool descriptions. This is enforced by the
type system: synthesis modules accept `ToolSpecNoDesc`, which structurally cannot carry
description text, and two dedicated tests assert that no description string reaches a generation
prompt and no eval-generation template reaches the rewriter. Without this, the optimizer is
grading its own homework.

## Non-goals

- **No claims about weight-level self-improvement or RSI.** This is automated prompt optimization
  for a specific, underexamined surface.
- **No support for tools with auth side effects in v1.** Write and destructive tools are
  classified and never executed; they still get description optimization via non-executing eval
  items.
- **No agent framework.** The harness is a minimal loop. Bring your own agent for production.

## Configuration

Copy `mcpopt.yaml` to your project root and edit. Every field is documented inline. Key knobs:
`eval.review_budget` (tightens gates until the flagged fraction fits), `optimize.accept_min_gain`
(points of selection accuracy required to accept a rewrite), `optimize.desc_token_cap`
(hard cap so rewrites cannot win by getting longer), and `budget_usd` (hard stop per run).

## Reproducing the experiments

Every experiment is one committed YAML plus one command; all runs are resumable from JSONL logs
and re-runs hit the disk cache.

```bash
bash experiments/run_all.sh      # regenerates every table and figure from cached logs
```

See `experiments/README.md` for the E1-E6 matrix.

## Development

```bash
uv sync --dev
uv run pytest
uv run ruff check .
```

The three fixture servers under `tests/fixtures/servers/` have deliberately messy schemas
(missing descriptions, anyOf unions, deep nesting). They are golden regression tests: any MCP SDK
upgrade must pass them before merge.

## Status

**Code complete, results pending.** Every module in the pipeline is implemented and tested
offline against fixture servers: introspection, classification, sampling, grounding,
back-translation, confusion mining, quality gates, review queue, measurement harness, metrics and
statistics, the optimizer loop, and reporting.

What that does *not* include: E1–E6 results, baseline sanity bands, and the cross-model transfer
matrix. Those require real API spend against real MCP servers. Shipping the library is a
prerequisite for the research, not a substitute for it. See
[docs/BUILD-PLAN.md](docs/BUILD-PLAN.md) and [experiments/README.md](experiments/README.md).

One caveat worth stating up front: the round-trip gate is supposed to run on a **different model
family** than back-translation, since that independence is what makes it a verifier rather than
an echo. `mcpopt` warns when your config puts both on one provider. If you run it that way,
hand-audit a sample and report the label-error rate.

Out of scope for v1, tracked for v2:

- **Multi-tool chains** — tasks whose ground truth is an ordered call sequence, requiring
  trajectory-level metrics and a chain sampler.
- **Continuous mode** — watch production traces and mine real failures into the eval set,
  replacing the synthetic distribution with the true one.
- **Memory integration** — persist accepted rewrites and failure clusters as an improvement
  substrate.

## Limitations

The synthetic task distribution is not the real usage distribution; `mcpopt` reports the
correlation between synthetic and hand-written holdout deltas so you can see how far to trust it.
Tasks are single-call in v1. Prompts and gates are English-only. The round-trip gate costs API
calls, and its model can leak its own quirks into labels; rotate the gate model and audit a
sample by hand.

## License

MIT
