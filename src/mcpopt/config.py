"""``mcpopt.yaml`` loading (plan §7.3).

Every model choice, threshold, and budget lives here rather than in code, so an
experiment is one committed YAML plus one command and the config that produced a
result is recoverable from git.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = "mcpopt.yaml"


@dataclass
class ModelConfig:
    #: Generation. Fluent and cheap; run hot for phrasing diversity.
    backtranslate: str = "xai/grok-4"
    #: The verifier. Should be a different family from backtranslate; when it is
    #: not, the gate is closer to an echo and the label-error rate needs
    #: reporting from a hand-audited sample.
    roundtrip: str = "xai/grok-3"
    #: The agent under test. T=0.
    agent: str = "xai/grok-4"
    #: Low volume, high leverage. Spend here.
    rewriter: str = "xai/grok-4"
    #: Ambiguous read/write/destructive calls only.
    classify: str = "xai/grok-3"

    def families(self) -> set[str]:
        return {m.split("/")[0] for m in (self.backtranslate, self.roundtrip)}

    @property
    def roundtrip_is_independent(self) -> bool:
        """Whether the verifier is a different provider from the generator."""
        return self.backtranslate.split("/")[0] != self.roundtrip.split("/")[0]


@dataclass
class EvalConfig:
    n_tasks: int = 200
    review_budget: float = 0.20
    distractors: int = 5
    entropy_flag_bits: float = 0.7
    roundtrip_k: int = 5
    max_harvest_calls: int = 25
    seed: int = 0


@dataclass
class OptimizeSettings:
    max_rounds: int = 8
    plateau_rounds: int = 3
    accept_min_gain: float = 2.0
    max_regression: float = 1.0
    desc_token_cap: int = 120
    block_token_cap: int = 1800
    candidates_per_round: int = 3
    clusters_per_round: int = 3
    #: E3 ablation.
    gate_enabled: bool = True
    #: E4 ablation: "pair" or "single".
    mode: str = "pair"


@dataclass
class Config:
    server: str = ""
    models: ModelConfig = field(default_factory=ModelConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    optimize: OptimizeSettings = field(default_factory=OptimizeSettings)
    classify_overrides: dict[str, str] = field(default_factory=dict)
    #: Hard stop per run, not a guideline.
    budget_usd: float | None = 60.0
    cache_dir: str = ".cache/mcpopt"

    def to_optimize_config(self) -> Any:
        from .optimize.loop import OptimizeConfig

        return OptimizeConfig(
            max_rounds=self.optimize.max_rounds,
            plateau_rounds=self.optimize.plateau_rounds,
            accept_min_gain=self.optimize.accept_min_gain,
            max_regression=self.optimize.max_regression,
            desc_token_cap=self.optimize.desc_token_cap,
            block_token_cap=self.optimize.block_token_cap,
            candidates_per_round=self.optimize.candidates_per_round,
            clusters_per_round=self.optimize.clusters_per_round,
            gate_enabled=self.optimize.gate_enabled,
            mode=self.optimize.mode,
            rewriter_model=self.models.rewriter,
        )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _merge(dataclass_instance: Any, raw: dict[str, Any] | None) -> Any:
    if not raw:
        return dataclass_instance
    for key, value in raw.items():
        if hasattr(dataclass_instance, key):
            setattr(dataclass_instance, key, value)
    return dataclass_instance


def load_config(path: str | Path | None = None) -> Config:
    """Load mcpopt.yaml, falling back to defaults when it is absent."""
    import yaml

    cfg = Config()
    p = Path(path or DEFAULT_CONFIG_PATH)
    if not p.exists():
        return cfg

    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    cfg.server = raw.get("server", cfg.server)
    cfg.budget_usd = raw.get("budget_usd", cfg.budget_usd)
    cfg.cache_dir = raw.get("cache_dir", cfg.cache_dir)
    cfg.classify_overrides = raw.get("classify_overrides") or {}
    _merge(cfg.models, raw.get("models"))
    _merge(cfg.eval, raw.get("eval"))
    _merge(cfg.optimize, raw.get("optimize"))
    return cfg


def independence_warning(cfg: Config) -> str | None:
    """Flag a same-provider generator and verifier. Silence here would be dishonest."""
    if cfg.models.roundtrip_is_independent:
        return None
    return (
        f"round-trip gate ({cfg.models.roundtrip}) shares a provider with back-translation "
        f"({cfg.models.backtranslate}). The gate is meant to be an independent verifier; "
        "with one provider it is closer to an echo. Audit a sample by hand and report the "
        "label-error rate, or configure a second provider."
    )
