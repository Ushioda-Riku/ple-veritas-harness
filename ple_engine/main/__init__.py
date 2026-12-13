"""Layer 2: Two-Phase Constrained Solver (Phase A/B + IIS Expansion) & Physics/3D BVH Verifier."""

from .physics_bvh import (
    AABB,
    Capsule3D,
    ResidualItem,
    aabb_clearance_pairs,
    capsule_clearance_check,
    check_darcy_weisbach,
    check_mass_energy_balance,
    check_nec_cable,
    check_static_equilibrium,
    verify_2d_setbacks,
)
from .solver import (
    BalanceLaw,
    CatalogOption,
    CatalogSlot,
    ConstraintSpec,
    FeasibilityReport,
    IISResult,
    OptimizationResult,
    TwoPhaseEngineeringSolver,
)

__all__ = [
    "AABB",
    "BalanceLaw",
    "Capsule3D",
    "CatalogOption",
    "CatalogSlot",
    "ConstraintSpec",
    "FeasibilityReport",
    "IISResult",
    "OptimizationResult",
    "ResidualItem",
    "TwoPhaseEngineeringSolver",
    "aabb_clearance_pairs",
    "capsule_clearance_check",
    "check_darcy_weisbach",
    "check_mass_energy_balance",
    "check_nec_cable",
    "check_static_equilibrium",
    "verify_2d_setbacks",
]
