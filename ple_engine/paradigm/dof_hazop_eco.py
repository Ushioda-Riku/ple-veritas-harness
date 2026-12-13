"""Paradigm-Shift Engineering Modules (Pure Python stdlib, zero mocks):
1. DoFPlanner: Pre-execution Degrees-of-Freedom audit (N_DoF = |V| - |E|) + Tarjan SCC partitioning.
2. HazopProber: 6-Guideword (MORE, LESS, REVERSE, NO, AS_WELL_AS, OTHER_THAN) perturbation stress-tester.
3. ECOPatcher: Minimal Cone-of-Influence (COI) SSA dependency tracker isolating patch_files vs frozen_files.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence


# =============================================================================
# 1. Pre-Execution Degrees-of-Freedom (DoF) Audit & Tarjan SCC Partitioning
# =============================================================================

@dataclass(frozen=True)
class DoFReport:
    n_variables: int
    n_known_specs: int
    n_unknowns: int
    n_equations: int
    dof: int
    status: str  # "WELL_POSED" | "UNDER_CONSTRAINED" | "OVER_CONSTRAINED"
    scc_blocks: list[list[str]]
    cyclic_blocks: list[list[str]]
    unreferenced_unknowns: list[str]


def audit_degrees_of_freedom(
    variables: Sequence[str],
    known_specs: Sequence[str],
    equations: Mapping[str, Sequence[str]],
    dependencies: Mapping[str, Sequence[str]] | None = None,
) -> DoFReport:
    """Audit N_DoF = |V_unknown| - |E| and partition equation graph via Tarjan SCC."""
    var_set = set(variables)
    known_set = set(known_specs) & var_set
    unknowns = sorted(var_set - known_set)

    referenced: set[str] = set()
    for eq_vars in equations.values():
        referenced.update(eq_vars)
    unreferenced = sorted(u for u in unknowns if u not in referenced)

    dof = len(unknowns) - len(equations)
    if dof == 0:
        status = "WELL_POSED"
    elif dof > 0:
        status = "UNDER_CONSTRAINED"
    else:
        status = "OVER_CONSTRAINED"

    adj = dict(dependencies or {})
    nodes = sorted(set(adj.keys()) | {w for dsts in adj.values() for w in dsts})
    idx_gen = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs_rev: list[list[str]] = []

    def dfs(v: str) -> None:
        nonlocal idx_gen
        indices[v] = lowlink[v] = idx_gen
        idx_gen += 1
        stack.append(v)
        on_stack.add(v)
        for w in adj.get(v, ()):
            if w not in indices:
                dfs(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            sccs_rev.append(comp)

    for n in nodes:
        if n not in indices:
            dfs(n)

    sccs = list(reversed(sccs_rev))
    cyclic = [
        c for c in sccs
        if len(c) > 1 or (len(c) == 1 and c[0] in adj.get(c[0], ()))
    ]

    return DoFReport(
        n_variables=len(var_set),
        n_known_specs=len(known_set),
        n_unknowns=len(unknowns),
        n_equations=len(equations),
        dof=dof,
        status=status,
        scc_blocks=sccs,
        cyclic_blocks=cyclic,
        unreferenced_unknowns=unreferenced,
    )


# =============================================================================
# 2. HAZOP 6-Guideword Adversarial Deviation Prober
# =============================================================================

@dataclass(frozen=True)
class HazopFinding:
    guideword: str
    parameter: str
    perturbed_value: Any
    constraint_id: str
    baseline_margin: float
    perturbed_margin: float
    inverted: bool


@dataclass(frozen=True)
class HazopReport:
    n_probes: int
    n_inversions: int
    findings: list[HazopFinding]

    def to_eco_triggers(self) -> list[str]:
        return sorted({f.parameter for f in self.findings if f.inverted})


def run_hazop_probe(
    calc_fn: Callable[[dict[str, Any]], dict[str, float]],
    nominal_params: Mapping[str, Any],
    limits: Mapping[str, tuple[str, float]],  # constraint_id -> ("<=" | ">=", limit)
    perturb_scale: float = 0.15,
    other_than_overrides: Mapping[str, list[Any]] | None = None,
) -> HazopReport:
    """Stress-test a calculation callable with 6 HAZOP guidewords to detect margin inversions."""
    base_out = calc_fn(dict(nominal_params))

    def _margin(out: dict[str, float], cid: str, op: str, lim: float) -> float:
        val = float(out[cid])
        return (lim - val) if op == "<=" else (val - lim)

    findings: list[HazopFinding] = []
    probes = 0
    overrides = other_than_overrides or {}

    for param, nom_val in nominal_params.items():
        cases: list[tuple[str, Any]] = []
        if isinstance(nom_val, (int, float)) and not isinstance(nom_val, bool):
            cases.append(("MORE", nom_val * (1.0 + perturb_scale)))
            cases.append(("LESS", nom_val * (1.0 - perturb_scale)))
            cases.append(("REVERSE", -nom_val))
            cases.append(("NO", 0.0))
            cases.append(("AS_WELL_AS", nom_val * (1.0 + 2.0 * perturb_scale)))
        for alt in overrides.get(param, []):
            cases.append(("OTHER_THAN", alt))

        for gw, pval in cases:
            probes += 1
            trial = dict(nominal_params)
            trial[param] = pval
            try:
                out = calc_fn(trial)
            except Exception:
                continue
            for cid, (op, lim) in limits.items():
                if cid not in base_out or cid not in out:
                    continue
                m_base = _margin(base_out, cid, op, lim)
                m_pert = _margin(out, cid, op, lim)
                if m_base >= 0.0 and m_pert < 0.0:
                    findings.append(
                        HazopFinding(
                            guideword=gw,
                            parameter=param,
                            perturbed_value=pval,
                            constraint_id=cid,
                            baseline_margin=round(m_base, 6),
                            perturbed_margin=round(m_pert, 6),
                            inverted=True,
                        )
                    )

    return HazopReport(n_probes=probes, n_inversions=len(findings), findings=findings)


# =============================================================================
# 3. Minimal Cone-of-Influence (COI) ECO Patcher on SSA Dependency Graph
# =============================================================================

@dataclass(frozen=True)
class ECOTicket:
    trigger_vars: tuple[str, ...]
    affected_vars: tuple[str, ...]
    patch_files: tuple[str, ...]
    frozen_files: tuple[str, ...]


class ECOPatcher:
    """Tracks SSA variable -> downstream variable & deliverable file dependencies for minimal ECO patches."""

    def __init__(self) -> None:
        self._downstream: dict[str, set[str]] = {}
        self._var_to_files: dict[str, set[str]] = {}
        self._all_files: set[str] = set()

    def add_dependency(self, upstream_var: str, downstream_var: str) -> None:
        self._downstream.setdefault(upstream_var, set()).add(downstream_var)

    def bind_file(self, var_name: str, file_path: str) -> None:
        self._var_to_files.setdefault(var_name, set()).add(file_path)
        self._all_files.add(file_path)

    def generate_ticket(self, changed_vars: Sequence[str]) -> ECOTicket:
        visited: set[str] = set()
        q = deque(changed_vars)
        while q:
            cur = q.popleft()
            if cur in visited:
                continue
            visited.add(cur)
            for nxt in self._downstream.get(cur, ()):
                if nxt not in visited:
                    q.append(nxt)

        patch_files: set[str] = set()
        for v in visited:
            patch_files.update(self._var_to_files.get(v, ()))
        frozen_files = self._all_files - patch_files

        return ECOTicket(
            trigger_vars=tuple(sorted(set(changed_vars))),
            affected_vars=tuple(sorted(visited)),
            patch_files=tuple(sorted(patch_files)),
            frozen_files=tuple(sorted(frozen_files)),
        )
