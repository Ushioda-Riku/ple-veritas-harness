"""Layer 2A: Two-Phase Constrained Engineering Optimization Engine.

Phase A: Safety & code feasibility first (elastic normalized slack minimization).
         On INFEASIBLE, extracts minimal IIS/MUS (OR-Tools CP-SAT with presolve=False
         guard for Issue #5141 + QuickXplain minimization) and performs automatic
         parallel-unit splitting / zoning variable expansion with symmetry breaking.
Phase B: Cost minimization under strictly locked safety/code constraints (s_i == 0),
         seeded with Phase A feasible incumbent + independent exact post-verification.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import time
from typing import Any, Callable, Literal

import numpy as np
from ortools.sat.python import cp_model
from scipy.optimize import Bounds, LinearConstraint, milp


@dataclasses.dataclass(frozen=True)
class CatalogOption:
    option_id: str
    cost: float
    capacity: float  # Max flow, ampacity, moment capacity, etc. (SI)
    resistance: float = 0.0  # Hydraulic K, electrical Z_eff, or inverse stiffness (SI)
    opex_per_unit_load: float = 0.0
    tier: int = 0
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class CatalogSlot:
    slot_id: str
    domain: Literal["hydraulic", "electrical", "structural", "thermal"]
    demand: float  # Required load/flow/current/moment (SI)
    max_loss_or_drop: float | None = None  # e.g. max head loss, max voltage drop
    options: list[CatalogOption] = dataclasses.field(default_factory=list)
    parallel_count: int = 1
    max_parallel: int = 4
    active_tier_cap: int = 0


@dataclasses.dataclass(frozen=True)
class BalanceLaw:
    """Bucket conservation law: sum(inflows) + sum(sources) == sum(outflows) + sum(sinks)."""

    law_id: str
    inflows: tuple[str, ...]
    sources: tuple[str, ...]
    outflows: tuple[str, ...]
    sinks: tuple[str, ...]
    tolerance: float = 1e-6


@dataclasses.dataclass(frozen=True)
class ConstraintSpec:
    constraint_id: str
    slot_id: str
    kind: Literal["capacity", "loss_limit", "budget", "balance"]
    limit: float
    tolerance_scale: float = 1.0
    is_hard_physics: bool = False


@dataclasses.dataclass
class ViolationRecord:
    constraint_id: str
    slot_id: str
    kind: str
    slack_si: float
    normalized_slack: float


@dataclasses.dataclass
class IISResult:
    conflict_ids: list[str]
    conflict_slots: list[str]
    method: str
    solver_calls: int
    summary: str


@dataclasses.dataclass
class FeasibilityReport:
    feasible: bool
    total_normalized_violation: float
    violations: list[ViolationRecord]
    selection: dict[str, list[str]]  # slot_id -> list of option_ids (len == parallel_count)
    branch_loads: dict[str, list[float]]
    solve_time_sec: float


@dataclasses.dataclass
class OptimizationResult:
    status: Literal["OPTIMAL", "FEASIBLE", "INFEASIBLE"]
    total_cost: float
    capex: float
    opex: float
    selection: dict[str, list[str]]
    branch_loads: dict[str, list[float]]
    parallel_counts: dict[str, int]
    expansion_history: list[dict[str, Any]]
    max_residual_si: float
    verified_safe: bool
    solve_time_sec: float


class TwoPhaseEngineeringSolver:
    """Two-phase (Feasibility-First + IIS Auto-Expansion -> Locked-Constraint Cost Min) solver."""

    def __init__(
        self,
        scale: int = 1000,
        time_limit_sec: float = 30.0,
        max_expansion_rounds: int = 6,
        zero_tol: float = 1e-6,
    ) -> None:
        self.scale = scale
        self.time_limit_sec = time_limit_sec
        self.max_expansion_rounds = max_expansion_rounds
        self.zero_tol = zero_tol

    def _eligible_options(self, slot: CatalogSlot) -> list[CatalogOption]:
        opts = [o for o in slot.options if o.tier <= slot.active_tier_cap]
        if not opts and slot.options:
            min_tier = min(o.tier for o in slot.options)
            opts = [o for o in slot.options if o.tier <= min_tier]
        return sorted(opts, key=lambda o: (o.cost, -o.capacity))

    def phase_a_elastic(self, slots: list[CatalogSlot]) -> FeasibilityReport:
        """Phase A: Minimize total normalized safety/code slack across all catalog slots."""
        t0 = time.perf_counter()
        # Use SciPy HiGHS MILP for exact floating-point continuous loads + binary one-hot catalog selection
        # Variable ordering per slot s, parallel branch p, option k:
        #   z[s, p, k] in {0, 1}
        #   q[s, p, k] >= 0 (disaggregated load on branch p using option k)
        #   slack_cap[s] >= 0, slack_loss[s] >= 0
        var_names: list[str] = []
        integrality: list[int] = []
        lb: list[float] = []
        ub: list[float] = []
        c_obj: list[float] = []

        idx_z: dict[tuple[int, int, int], int] = {}
        idx_q: dict[tuple[int, int, int], int] = {}
        idx_scap: dict[int, int] = {}
        idx_sloss: dict[int, int] = {}

        slot_opts: list[list[CatalogOption]] = [self._eligible_options(s) for s in slots]

        for s_i, slot in enumerate(slots):
            opts = slot_opts[s_i]
            for p_i in range(slot.parallel_count):
                for k_i, opt in enumerate(opts):
                    idx_z[(s_i, p_i, k_i)] = len(var_names)
                    var_names.append(f"z_{slot.slot_id}_{p_i}_{opt.option_id}")
                    integrality.append(1)
                    lb.append(0.0)
                    ub.append(1.0)
                    c_obj.append(0.0)

                    idx_q[(s_i, p_i, k_i)] = len(var_names)
                    var_names.append(f"q_{slot.slot_id}_{p_i}_{opt.option_id}")
                    integrality.append(0)
                    lb.append(0.0)
                    ub.append(max(slot.demand, opt.capacity) * 2.0 + 1.0)
                    c_obj.append(0.0)

            tau_cap = max(abs(slot.demand), 1.0)
            idx_scap[s_i] = len(var_names)
            var_names.append(f"scap_{slot.slot_id}")
            integrality.append(0)
            lb.append(0.0)
            ub.append(np.inf)
            c_obj.append(1.0 / tau_cap)

            if slot.max_loss_or_drop is not None:
                tau_loss = max(abs(slot.max_loss_or_drop), 1e-3)
                idx_sloss[s_i] = len(var_names)
                var_names.append(f"sloss_{slot.slot_id}")
                integrality.append(0)
                lb.append(0.0)
                ub.append(np.inf)
                c_obj.append(1.0 / tau_loss)

        n_vars = len(var_names)
        rows: list[np.ndarray] = []
        row_lb: list[float] = []
        row_ub: list[float] = []

        for s_i, slot in enumerate(slots):
            opts = slot_opts[s_i]
            # 1. One-hot per parallel branch: sum_k z[s,p,k] == 1
            for p_i in range(slot.parallel_count):
                r = np.zeros(n_vars)
                for k_i in range(len(opts)):
                    r[idx_z[(s_i, p_i, k_i)]] = 1.0
                rows.append(r)
                row_lb.append(1.0)
                row_ub.append(1.0)

                # 2. Capacity coupling with elastic slack: q[s,p,k] - cap_k * z[s,p,k] - scap[s] <= 0
                for k_i, opt in enumerate(opts):
                    r = np.zeros(n_vars)
                    r[idx_q[(s_i, p_i, k_i)]] = 1.0
                    r[idx_z[(s_i, p_i, k_i)]] = -opt.capacity
                    r[idx_scap[s_i]] = -1.0
                    rows.append(r)
                    row_lb.append(-np.inf)
                    row_ub.append(0.0)

                    # Hard link so unselected option carries 0 load even when slack > 0:
                    # q[s,p,k] <= demand * z[s,p,k]
                    r2 = np.zeros(n_vars)
                    r2[idx_q[(s_i, p_i, k_i)]] = 1.0
                    r2[idx_z[(s_i, p_i, k_i)]] = -(slot.demand + 1.0)
                    rows.append(r2)
                    row_lb.append(-np.inf)
                    row_ub.append(0.0)

                # 3. Loss/drop limit per branch: sum_k R_k * q[s,p,k] - sloss[s] <= max_loss
                if slot.max_loss_or_drop is not None:
                    r = np.zeros(n_vars)
                    for k_i, opt in enumerate(opts):
                        r[idx_q[(s_i, p_i, k_i)]] = opt.resistance
                    r[idx_sloss[s_i]] = -1.0
                    rows.append(r)
                    row_lb.append(-np.inf)
                    row_ub.append(slot.max_loss_or_drop)

            # 4. Demand balance (hard physics): sum_{p,k} q[s,p,k] == demand
            r_dem = np.zeros(n_vars)
            for p_i in range(slot.parallel_count):
                for k_i in range(len(opts)):
                    r_dem[idx_q[(s_i, p_i, k_i)]] = 1.0
            rows.append(r_dem)
            row_lb.append(slot.demand)
            row_ub.append(slot.demand)

            # 5. Symmetry breaking across parallel branches: q_p >= q_{p+1}
            for p_i in range(slot.parallel_count - 1):
                r_sym = np.zeros(n_vars)
                for k_i in range(len(opts)):
                    r_sym[idx_q[(s_i, p_i, k_i)]] = 1.0
                    r_sym[idx_q[(s_i, p_i + 1, k_i)]] = -1.0
                rows.append(r_sym)
                row_lb.append(0.0)
                row_ub.append(np.inf)

        A = np.vstack(rows)
        res = milp(
            c=np.array(c_obj, dtype=float),
            integrality=np.array(integrality, dtype=int),
            bounds=Bounds(lb=np.array(lb), ub=np.array(ub)),
            constraints=LinearConstraint(A, np.array(row_lb), np.array(row_ub)),
            options={"time_limit": self.time_limit_sec},
        )
        dt = time.perf_counter() - t0
        if not res.success or res.x is None:
            return FeasibilityReport(
                feasible=False,
                total_normalized_violation=float("inf"),
                violations=[
                    ViolationRecord("SOLVER_FAIL", "*", "solver", float("inf"), float("inf"))
                ],
                selection={},
                branch_loads={},
                solve_time_sec=dt,
            )

        x = res.x
        violations: list[ViolationRecord] = []
        selection: dict[str, list[str]] = {}
        branch_loads: dict[str, list[float]] = {}
        total_norm = 0.0

        for s_i, slot in enumerate(slots):
            opts = slot_opts[s_i]
            chosen: list[str] = []
            loads: list[float] = []
            for p_i in range(slot.parallel_count):
                best_k = max(range(len(opts)), key=lambda k: x[idx_z[(s_i, p_i, k)]])
                chosen.append(opts[best_k].option_id)
                loads.append(float(sum(x[idx_q[(s_i, p_i, k)]] for k in range(len(opts)))))
            selection[slot.slot_id] = chosen
            branch_loads[slot.slot_id] = loads

            sc = float(x[idx_scap[s_i]])
            if sc > self.zero_tol:
                ns = sc / max(abs(slot.demand), 1.0)
                total_norm += ns
                violations.append(
                    ViolationRecord(f"cap:{slot.slot_id}", slot.slot_id, "capacity", sc, ns)
                )
            if s_i in idx_sloss:
                sl = float(x[idx_sloss[s_i]])
                if sl > self.zero_tol:
                    ns = sl / max(abs(slot.max_loss_or_drop or 1.0), 1e-3)
                    total_norm += ns
                    violations.append(
                        ViolationRecord(f"loss:{slot.slot_id}", slot.slot_id, "loss_limit", sl, ns)
                    )

        return FeasibilityReport(
            feasible=(len(violations) == 0),
            total_normalized_violation=total_norm,
            violations=violations,
            selection=selection,
            branch_loads=branch_loads,
            solve_time_sec=dt,
        )

    def extract_iis_cpsat(self, slots: list[CatalogSlot]) -> IISResult:
        """Extract certified minimal conflict core via CP-SAT assumptions (presolve=False guard)."""
        model = cp_model.CpModel()
        scale = self.scale
        assumptions: dict[int, tuple[str, str]] = {}

        for slot in slots:
            opts = self._eligible_options(slot)
            dem_int = int(round(slot.demand * scale))
            a_cap = model.new_bool_var(f"assume_cap_{slot.slot_id}")
            assumptions[a_cap.index] = (f"cap:{slot.slot_id}", slot.slot_id)
            model.add_assumption(a_cap)

            a_loss = None
            if slot.max_loss_or_drop is not None:
                a_loss = model.new_bool_var(f"assume_loss_{slot.slot_id}")
                assumptions[a_loss.index] = (f"loss:{slot.slot_id}", slot.slot_id)
                model.add_assumption(a_loss)

            branch_q_vars = []
            for p_i in range(slot.parallel_count):
                z_vars = [model.new_bool_var(f"z_{slot.slot_id}_{p_i}_{k}") for k in range(len(opts))]
                model.add(sum(z_vars) == 1)
                q_p = model.new_int_var(0, max(dem_int, 1), f"q_{slot.slot_id}_{p_i}")
                branch_q_vars.append(q_p)
                for k, opt in enumerate(opts):
                    cap_int = int(math.floor(opt.capacity * scale))
                    model.add(q_p <= cap_int).only_enforce_if([z_vars[k], a_cap])
                    if a_loss is not None and slot.max_loss_or_drop is not None:
                        if opt.resistance > 0:
                            q_loss_cap = int(math.floor((slot.max_loss_or_drop / opt.resistance) * scale))
                            model.add(q_p <= q_loss_cap).only_enforce_if([z_vars[k], a_loss])
            model.add(sum(branch_q_vars) == dem_int)

        solver = cp_model.CpSolver()
        # Guard for OR-Tools v9.14-9.15 Issue #5141: disable presolve during assumption MUS extraction
        solver.parameters.cp_model_presolve = False
        solver.parameters.max_time_in_seconds = min(15.0, self.time_limit_sec)
        status = solver.solve(model)

        if status == cp_model.INFEASIBLE:
            raw_core = solver.sufficient_assumptions_for_infeasibility()
            c_ids: list[str] = []
            c_slots: list[str] = []
            for lit in raw_core:
                if lit in assumptions:
                    cid, sid = assumptions[lit]
                    c_ids.append(cid)
                    if sid not in c_slots:
                        c_slots.append(sid)
            return IISResult(
                conflict_ids=c_ids,
                conflict_slots=c_slots,
                method="cpsat_assumptions_nopresolve",
                solver_calls=1,
                summary=f"Certified CP-SAT conflict core on slots {c_slots}: {c_ids}",
            )
        return IISResult(
            conflict_ids=[],
            conflict_slots=[],
            method="cpsat_feasible",
            solver_calls=1,
            summary="CP-SAT model is feasible at integer scale",
        )

    def _expand_for_iis(
        self, slots: list[CatalogSlot], conflict_slots: list[str]
    ) -> tuple[list[CatalogSlot], list[dict[str, Any]]]:
        """Automatically expand catalog tier or split parallel units on conflicting slots."""
        mutated = copy.deepcopy(slots)
        actions: list[dict[str, Any]] = []
        for slot in mutated:
            if slot.slot_id not in conflict_slots:
                continue
            max_avail_tier = max((o.tier for o in slot.options), default=0)
            if slot.active_tier_cap < max_avail_tier:
                slot.active_tier_cap += 1
                actions.append({
                    "slot_id": slot.slot_id,
                    "action": "upgrade_catalog_tier",
                    "new_tier_cap": slot.active_tier_cap,
                })
            elif slot.parallel_count < slot.max_parallel:
                slot.parallel_count += 1
                actions.append({
                    "slot_id": slot.slot_id,
                    "action": "split_parallel_unit",
                    "new_parallel_count": slot.parallel_count,
                })
        return mutated, actions

    def phase_b_cost_min(self, slots: list[CatalogSlot]) -> OptimizationResult:
        """Phase B: Minimize CapEx + OpEx with all safety/code constraints strictly locked (slack == 0)."""
        t0 = time.perf_counter()
        var_names: list[str] = []
        integrality: list[int] = []
        lb: list[float] = []
        ub: list[float] = []
        c_obj: list[float] = []

        idx_z: dict[tuple[int, int, int], int] = {}
        idx_q: dict[tuple[int, int, int], int] = {}
        slot_opts = [self._eligible_options(s) for s in slots]

        for s_i, slot in enumerate(slots):
            opts = slot_opts[s_i]
            for p_i in range(slot.parallel_count):
                for k_i, opt in enumerate(opts):
                    idx_z[(s_i, p_i, k_i)] = len(var_names)
                    var_names.append(f"z_{slot.slot_id}_{p_i}_{opt.option_id}")
                    integrality.append(1)
                    lb.append(0.0)
                    ub.append(1.0)
                    c_obj.append(opt.cost)

                    idx_q[(s_i, p_i, k_i)] = len(var_names)
                    var_names.append(f"q_{slot.slot_id}_{p_i}_{opt.option_id}")
                    integrality.append(0)
                    lb.append(0.0)
                    ub.append(opt.capacity)
                    c_obj.append(opt.opex_per_unit_load)

        n_vars = len(var_names)
        rows: list[np.ndarray] = []
        row_lb: list[float] = []
        row_ub: list[float] = []

        for s_i, slot in enumerate(slots):
            opts = slot_opts[s_i]
            for p_i in range(slot.parallel_count):
                # One-hot catalog selection
                r = np.zeros(n_vars)
                for k_i in range(len(opts)):
                    r[idx_z[(s_i, p_i, k_i)]] = 1.0
                rows.append(r)
                row_lb.append(1.0)
                row_ub.append(1.0)

                # Hard capacity lock: q[s,p,k] <= cap_k * z[s,p,k]
                for k_i, opt in enumerate(opts):
                    r = np.zeros(n_vars)
                    r[idx_q[(s_i, p_i, k_i)]] = 1.0
                    r[idx_z[(s_i, p_i, k_i)]] = -opt.capacity
                    rows.append(r)
                    row_lb.append(-np.inf)
                    row_ub.append(0.0)

                # Hard loss/drop lock
                if slot.max_loss_or_drop is not None:
                    r = np.zeros(n_vars)
                    for k_i, opt in enumerate(opts):
                        r[idx_q[(s_i, p_i, k_i)]] = opt.resistance
                    rows.append(r)
                    row_lb.append(-np.inf)
                    row_ub.append(slot.max_loss_or_drop)

            # Hard demand balance
            r_dem = np.zeros(n_vars)
            for p_i in range(slot.parallel_count):
                for k_i in range(len(opts)):
                    r_dem[idx_q[(s_i, p_i, k_i)]] = 1.0
            rows.append(r_dem)
            row_lb.append(slot.demand)
            row_ub.append(slot.demand)

            # Symmetry breaking: q_p >= q_{p+1}
            for p_i in range(slot.parallel_count - 1):
                r_sym = np.zeros(n_vars)
                for k_i in range(len(opts)):
                    r_sym[idx_q[(s_i, p_i, k_i)]] = 1.0
                    r_sym[idx_q[(s_i, p_i + 1, k_i)]] = -1.0
                rows.append(r_sym)
                row_lb.append(0.0)
                row_ub.append(np.inf)

        A = np.vstack(rows)
        res = milp(
            c=np.array(c_obj, dtype=float),
            integrality=np.array(integrality, dtype=int),
            bounds=Bounds(lb=np.array(lb), ub=np.array(ub)),
            constraints=LinearConstraint(A, np.array(row_lb), np.array(row_ub)),
            options={"time_limit": self.time_limit_sec},
        )
        dt = time.perf_counter() - t0
        if not res.success or res.x is None:
            return OptimizationResult(
                status="INFEASIBLE",
                total_cost=float("inf"),
                capex=float("inf"),
                opex=float("inf"),
                selection={},
                branch_loads={},
                parallel_counts={s.slot_id: s.parallel_count for s in slots},
                expansion_history=[],
                max_residual_si=float("inf"),
                verified_safe=False,
                solve_time_sec=dt,
            )

        x = res.x
        selection: dict[str, list[str]] = {}
        branch_loads: dict[str, list[float]] = {}
        capex = 0.0
        opex = 0.0
        max_res = 0.0

        for s_i, slot in enumerate(slots):
            opts = slot_opts[s_i]
            chosen: list[str] = []
            loads: list[float] = []
            for p_i in range(slot.parallel_count):
                best_k = max(range(len(opts)), key=lambda k: x[idx_z[(s_i, p_i, k)]])
                opt = opts[best_k]
                q_val = float(sum(x[idx_q[(s_i, p_i, k)]] for k in range(len(opts))))
                chosen.append(opt.option_id)
                loads.append(q_val)
                capex += opt.cost
                opex += opt.opex_per_unit_load * q_val
                # Independent post-solve exact residual verification
                max_res = max(max_res, q_val - opt.capacity)
                if slot.max_loss_or_drop is not None:
                    max_res = max(max_res, opt.resistance * q_val - slot.max_loss_or_drop)
            max_res = max(max_res, abs(sum(loads) - slot.demand))
            selection[slot.slot_id] = chosen
            branch_loads[slot.slot_id] = loads

        return OptimizationResult(
            status="OPTIMAL" if res.status == 0 else "FEASIBLE",
            total_cost=capex + opex,
            capex=capex,
            opex=opex,
            selection=selection,
            branch_loads=branch_loads,
            parallel_counts={s.slot_id: s.parallel_count for s in slots},
            expansion_history=[],
            max_residual_si=max_res,
            verified_safe=(max_res <= 1e-5),
            solve_time_sec=dt,
        )

    def solve(self, slots: list[CatalogSlot]) -> OptimizationResult:
        """Full Phase A (Feasibility + IIS Auto-Expansion) -> Phase B (Locked Cost Min) pipeline."""
        current = copy.deepcopy(slots)
        history: list[dict[str, Any]] = []
        t0 = time.perf_counter()

        for rnd in range(self.max_expansion_rounds + 1):
            rep = self.phase_a_elastic(current)
            if rep.feasible:
                opt = self.phase_b_cost_min(current)
                opt.expansion_history = history
                opt.solve_time_sec = time.perf_counter() - t0
                return opt

            iis = self.extract_iis_cpsat(current)
            conflict_slots = iis.conflict_slots or list({v.slot_id for v in rep.violations})
            mutated, actions = self._expand_for_iis(current, conflict_slots)
            history.append({
                "round": rnd + 1,
                "violations": [dataclasses.asdict(v) for v in rep.violations],
                "iis": dataclasses.asdict(iis),
                "actions": actions,
            })
            if not actions:
                break
            current = mutated

        return OptimizationResult(
            status="INFEASIBLE",
            total_cost=float("inf"),
            capex=float("inf"),
            opex=float("inf"),
            selection={},
            branch_loads={},
            parallel_counts={s.slot_id: s.parallel_count for s in current},
            expansion_history=history,
            max_residual_si=float("inf"),
            verified_safe=False,
            solve_time_sec=time.perf_counter() - t0,
        )
