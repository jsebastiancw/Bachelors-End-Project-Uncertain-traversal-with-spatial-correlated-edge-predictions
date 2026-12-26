"""
benchmark package
Unified RL & classical CTP benchmarking pipeline for SEVAC, MARVEL,
and baseline routing algorithms under Gaussian Process (GP) spatial disasters
with pluggable spatial blockage predictors (`none`, `tnpd`, `seal`, `gatv2`, `gp_oracle`).
"""

from benchmark.predictor_adapter import (
    SUPPORTED_PREDICTORS,
    UnifiedPredictorAdapter,
    build_predictor_adapter,
)
from benchmark.scenario_bank import (
    BUDGET_FACTORS,
    CANONICAL_NETWORKS,
    DISASTER_TYPES,
    SYNTHETIC_TOPOLOGIES,
    ScenarioBankConfig,
    build_or_load_scenario_bank,
    reconstruct_realization_gp_probs,
)

__all__ = [
    "SYNTHETIC_TOPOLOGIES",
    "CANONICAL_NETWORKS",
    "DISASTER_TYPES",
    "BUDGET_FACTORS",
    "ScenarioBankConfig",
    "build_or_load_scenario_bank",
    "reconstruct_realization_gp_probs",
    "SUPPORTED_PREDICTORS",
    "UnifiedPredictorAdapter",
    "build_predictor_adapter",
]
