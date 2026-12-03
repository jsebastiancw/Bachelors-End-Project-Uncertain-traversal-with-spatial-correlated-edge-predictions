"""
benchmark package
Unified standalone RL & classical CTP benchmarking pipeline for SEVAC, MARVEL,
and baseline routing algorithms under Gaussian Process (GP) spatial disasters
without SEAL blockage prediction (`predictor=None`).
"""

from benchmark.scenario_bank import (
    SYNTHETIC_TOPOLOGIES,
    CANONICAL_NETWORKS,
    DISASTER_TYPES,
    BUDGET_FACTORS,
    ScenarioBankConfig,
    build_or_load_scenario_bank,
)

__all__ = [
    "SYNTHETIC_TOPOLOGIES",
    "CANONICAL_NETWORKS",
    "DISASTER_TYPES",
    "BUDGET_FACTORS",
    "ScenarioBankConfig",
    "build_or_load_scenario_bank",
]
