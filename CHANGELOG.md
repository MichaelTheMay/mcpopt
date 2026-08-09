# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com); versioning is semver.

## [Unreleased]

## [0.5.0]

### Added
- Full CLI: `inspect`, `sample`, `evals`, `review`, `baseline`, `optimize`, `eval`, `report`.
- `mcpopt.yaml` config covering every model, threshold, and budget, with both ablation switches
  reachable from YAML so E3 and E4 are one config away.
- Local review queue: one keyboard-driven page, decisions persisted to JSONL immediately with a
  reviewer and timestamp.
- Report generation with a scope guard: `ReportScope.PAPER` refuses to emit opt-dev numbers,
  since opt-dev is where the acceptance gate measures.
- End-to-end synthesis pipeline, plus a test asserting no description text reaches any synthesis
  prompt across the whole lane rather than module by module.
- `experiments/` with the E1-E6 matrix, per-experiment configs, and `run_all.sh`, which
  regenerates every table from cached logs with no network access.

### Changed
- A same-provider generator and verifier now warns rather than passing silently.

## [0.4.0]

### Added
- Optimizer: 70/30 stratified splits, failure clustering, pair-wise rewriting, the acceptance
  gate, neighbor regression, and loop control with plateau detection.
- Constraints enforced as validators in code rather than as prompt text.
- Both ablations as config from the first commit: `gate_enabled` (E3) and `mode` (E4).

## [0.3.0]

### Added
- Measurement harness: minimal agent loop, dry-run for write and destructive tools, trace capture.
- Four locked metrics, paired bootstrap, exact-binomial McNemar, tokens-per-point.

## [0.2.0]

### Added
- Synthesis lane: Tier A/B/C grounding, ground-truth-first back-translation with an enforced
  generation matrix, confusion-pair mining, distractors.
- Quality gates and the R1-R7 review routing table.

### Fixed
- Confusion mining used a per-process-salted hash, so the same seed mined different pairs on
  every run. Now crc32.

## [0.1.0]

### Added
- MCP client wrapper over stdio and SSE with timeouts, retries, and structured errors.
- Schema normalization to `ToolSpec`, covering enums, formats, anyOf/oneOf unions, nullable
  list types, deep nesting, and arrays of objects.
- The description/eval firewall as a type (`ToolSpecNoDesc`) plus the two tests that defend it.
- Versioned, sha256-hashed prompt artifacts loaded by name.
- Golden fixture server with deliberately messy schemas, used as a permanent CI regression test.
