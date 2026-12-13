"""Paradigm-shift engineering modules (DoF Planner, HAZOP Prober, ECO COI Patcher)."""

from .dof_hazop_eco import (
    DoFReport,
    ECOPatcher,
    ECOTicket,
    HazopFinding,
    HazopReport,
    audit_degrees_of_freedom,
    run_hazop_probe,
)

__all__ = [
    "DoFReport",
    "ECOPatcher",
    "ECOTicket",
    "HazopFinding",
    "HazopReport",
    "audit_degrees_of_freedom",
    "run_hazop_probe",
]
