"""The optimization lane: cluster failures, rewrite descriptions, gate the result."""

from .accept import Deltas, Verdict, gate, neighbor_regression
from .cluster import Cluster, cluster_failures, failure_signature
from .loop import OptimizeConfig, OptimizeResult, optimize
from .rewrite import Candidate, propose, validate_candidate
from .split import HoldoutLeak, split_synthetic

__all__ = [
    "Candidate",
    "Cluster",
    "Deltas",
    "HoldoutLeak",
    "OptimizeConfig",
    "OptimizeResult",
    "Verdict",
    "cluster_failures",
    "failure_signature",
    "gate",
    "neighbor_regression",
    "optimize",
    "propose",
    "split_synthetic",
    "validate_candidate",
]
