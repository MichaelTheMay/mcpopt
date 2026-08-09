# mcpopt build plan

Derived from the project plan (kept locally, gitignored: it contains personal positioning
material not meant for a public repo). This file is the tracked, public version: what gets
built, in what order, with what test before each merge.

## Working agreement

- One branch per unit below, each independently testable offline. Open a PR, merge to `main`.
- No unit merges without its own tests passing and `ruff check` clean.
- Every LLM-touching module takes an injected `completion` callable so the suite runs with no
  network and no API key.
- Prompts live in `src/mcpopt/prompts/*.txt`, are loaded by name, and are sha256-hashed into
  every record's provenance. Never inline a prompt string.
- Two names that sound alike and are not: `gates.py` is *eval-item quality gating* (does this
  synthesized task deserve to exist). `optimize/accept.py` is the *rewrite acceptance gate*
  (does this candidate description earn its place). Do not merge them.

## What "code complete" does and does not mean

Code complete means every module is implemented and unit-tested offline against fixture
servers. It explicitly does **not** include:

- E1–E6 experimental results. Those require real API spend against real MCP servers.
- Baseline sanity bands (selection accuracy in the 55–85% window; synthetic and holdout within
  8 points). These are measured, not assumed, and they gate whether optimization is worth running.
- The transfer matrix, the plateau taxonomy, and every number in the paper.

Shipping the library is a prerequisite for the research, not a substitute for it.

## Units

| # | Branch | Contents | Test bar | Tag |
|---|--------|----------|----------|-----|
| 1 | `phase1/foundation` | `models.py`, `introspect.py`, `client.py`, `prompts.py`, prompt artifacts, messy fixture server | Golden normalization tests; client integration over stdio incl. error-result handling; both firewall tests | v0.1.0 |
| 2 | `phase1/classify-sampler` | `classify.py`, `sampler.py` | Heuristic + injected-LLM classification; 100 samples/tool 100% schema-valid; seeded reproducibility | |
| 3 | `phase3/metrics` | `metrics.py` | Paired bootstrap and McNemar asserted against hand-computed values | |
| 4 | `phase2/gates` | `gates.py`, R1–R7 routing table as data | Each routing rule fires on a constructed item; entropy math exact | |
| 5 | `phase2/synthesis` | `ground.py`, `backtranslate.py`, `confuse.py` | Tier A/B/C resolution order; firewall holds with injected completion; embedding fn injectable so no model download in CI | v0.2.0 |
| 6 | `phase3/harness` | `harness.py`, disk cache | Deterministic replay from cache; dry-run never executes write/destructive tools | v0.3.0 |
| 7 | `phase4/optimizer` | `optimize/{cluster,rewrite,accept,loop}.py` | Constraint enforcement in code (token caps, no param renaming, no invented capabilities); gate rejects a regressing candidate; plateau stop fires | v0.4.0 |
| 8 | `phase2/review-ui` | `review/app.py` | Route/decision persistence to JSONL with reviewer and timestamp | |
| 9 | `phase6/cli-report-review` | full `cli.py`, `report.py`, `config.py`, `pipeline.py`, `review/app.py`, `mcpopt.yaml`, experiment YAMLs, `run_all.sh` | CLI smoke tests against the fixture server; report scope guard; review decisions persist | v0.5.0 |

All nine units are merged. What remains is not code.

## What is left

1. **Run the baselines and check the sanity bands.** Baseline selection accuracy between 55% and
   85%, and synthetic within 8 points of holdout. Both are reasons to stop and fix rather than
   proceed and caveat.
2. **Resolve the verifier-independence question** (see below) before any headline run.
3. **E1 through E6**, per `experiments/README.md`. E2 and E3 are the ones that make this a paper.
4. **Write the paper** from the generated tables. Every figure comes from `report.py`; nothing is
   hand-made.

## Model configuration

All model choices are config-driven via `mcpopt.yaml` and routed through litellm, so any
provider works. Defaults target xAI (`xai/grok-*`, `XAI_API_KEY`).

**Open issue — round-trip gate independence.** The round-trip gate is supposed to run on a
*different model family* than back-translation. That independence is what makes the gate a
verifier rather than an echo. Running both on Grok weakens the claim and needs to be either
resolved (add a second provider for the gate) or reported honestly as a limitation, with the
label-error rate from a hand-audited sample quantifying the damage. Decide before the first
headline run, not after.

## Cost controls

`budget_usd` is a hard stop per run, not a guideline. All requests are disk-cached by
`(model, messages-hash)` so re-runs are free, and every run resumes from its JSONL log.
