# Experiments

Each experiment is one committed YAML plus one command. Configs are committed
*before* the run, so what produced a number is always recoverable.

All runs are resumable from their JSONL logs, and every model request is cached
by `(model, prompt, params)`, so a rerun costs nothing and `run_all.sh`
regenerates every table and figure from cached logs alone.

## First Time? Start Here (Cheap Smoke Test)

**Don't jump straight to E1.** Run `experiments/dev.yaml` first (~$2-3, Grok-3) to check that the whole pipeline works.

**Before you start**, set your Grok API key:

```bash
export XAI_API_KEY="your-key-here"
# Or add to .env (gitignored): XAI_API_KEY=your-key-here
```

Then run:

```bash
# 1. Smoke test: synthesize and check the eval set is reasonable
uv run python tests/probe_optimizer.py npx:@modelcontextprotocol/server-github experiments/dev.yaml

# Output will show:
# - Eval set composition (easy/med/hard, flagged count, Tier-C %)
# - Any warnings (high flag rate, Tier-C too high, etc.)
# - "✓ PASSED" if sanity checks look good

# 2. If PASSED: measure baseline accuracy against the synthesized evals
uv run mcpopt baseline npx:@modelcontextprotocol/server-github --evals evals/dev.jsonl -c experiments/dev.yaml

# 3. Check the sanity band: is baseline selection in [55%, 85%]?
cat runs/baseline/report.md | grep "synthetic-test"
```

**If baseline is outside [55%, 85%]**, your eval set is broken. The synthesizer or baseline is wrong — fix that before optimizing.

**If baseline looks good**, delete `experiments/dev.yaml` and proceed to the real experiments:

```bash
rm experiments/dev.yaml  # one-time, cheap config

# Now run E1 (the real experiment)
uv run mcpopt evals npx:@modelcontextprotocol/server-github -o evals/github.jsonl
uv run mcpopt baseline npx:@modelcontextprotocol/server-github --evals evals/github.jsonl
uv run mcpopt optimize npx:@modelcontextprotocol/server-github --evals evals/github.jsonl -c experiments/e1/default.yaml
```

## If Something Breaks

Collect this diagnostic data and share it:

```bash
# (1) Eval set composition
python -c "
import json
tasks = [json.loads(l) for l in open('evals/dev.jsonl')]
print(f'Total: {len(tasks)}')
print(f'Easy/Med/Hard: {sum(1 for t in tasks if t.get(\"difficulty\")==\"easy\")}/{sum(1 for t in tasks if t.get(\"difficulty\")==\"med\")}/{sum(1 for t in tasks if t.get(\"difficulty\")==\"hard\")}')
print(f'Flagged: {sum(1 for t in tasks if t.get(\"review\")==\"pending\")}')
print(f'Tier-C: {sum(1 for t in tasks if t.get(\"arg_tier\")==\"C\")}')
"

# (2) Baseline accuracy
cat runs/baseline/report.md | head -20

# (3) First 5 candidate rewrites (shows if optimizer is clustering)
head -5 runs/optimize/candidates.jsonl

# (4) Curve (is selection improving round-to-round?)
cat runs/optimize/report.md | grep -A 2 "opt-dev curve"
```

Send that and I'll know exactly where it broke.

| ID | Question | Design | Reportable either way |
|---|---|---|---|
| E1 | Does optimization lift held-out performance? | Baseline vs optimized, 4 metrics, all eval servers, synthetic test + holdout | Per-metric deltas with CIs |
| E2 | Do gains transfer across models? | Optimize with one agent, evaluate the frozen descriptions with three others | Transfer means descriptions encode model-agnostic semantics; no transfer means optimization overfits the optimizing model. Both are results |
| E3 | Is the acceptance gate load-bearing? | `gate_enabled: false`, 8 rounds, 2 servers | Quantifies the self-confirming-loop failure mode |
| E4 | Pair-wise vs single-tool rewriting? | `mode: single`, same budget, 2 servers | Expect pair-wise to win on selection; single may match on arguments |
| E5 | Where does it plateau, and why? | Extend to 12 rounds on one server, hand-classify 50 residual failures | Plateau curve plus a residual-failure taxonomy |
| E6 | Do synthetic and human evals agree? | Correlate per-condition deltas on synthetic test vs holdout | A low correlation is itself a finding about synthetic evals |

**E2 and E3 are the ones that make this a paper rather than a tool.** If time
collapses, cut elsewhere.

## Running

```bash
SRV=npx:@modelcontextprotocol/server-github

mcpopt evals    $SRV -o evals/github.jsonl
mcpopt review   evals/github.jsonl
mcpopt baseline $SRV --evals evals/github.jsonl

mcpopt optimize $SRV --evals evals/github.jsonl -c experiments/e1/github.yaml
mcpopt optimize $SRV --evals evals/github.jsonl -c experiments/e3/gate_off.yaml   --no-gate
mcpopt optimize $SRV --evals evals/github.jsonl -c experiments/e4/single_tool.yaml --mode single
mcpopt optimize $SRV --evals evals/github.jsonl -c experiments/e5/extended.yaml   --rounds 12

for m in gpt-4o llama-3.3-70b grok-3; do
  mcpopt eval $SRV --evals evals/github.jsonl --descriptions runs/e1/github/optimized.json --model $m
done

bash experiments/run_all.sh
```

## Before trusting any of it

Two sanity bands, checked at baseline:

- Baseline selection accuracy should land between 55% and 85%. Above it, the
  eval is too easy to show a lift. Below it, something is broken and the lift
  will be noise.
- Synthetic and holdout baselines should agree within 8 points. A wider gap
  means the synthetic distribution is off, and optimizing against it would
  improve the wrong thing.

Both are reasons to stop and fix, not to proceed and caveat.
