"""Loop 1 (Iter 21): Z-Buffer Scope Occlusion (ZBSO) Lattice for Revision Precedence.

Models a 60+ file engineering workspace as a partial-order lattice over canonical scope
coordinates (CSI sections, drawing sheets, detail callouts, equipment tags). Uses
Tarjan SCC cycle quarantine and a reverse-lattice Z-buffer sweep so superseded spans
are physically occluded (T2 full absorption, T3 residual clause splitting) while
informal emails/submittals (TRANSLUCENT) surface as ADVISORY_DRIFT without ever
overwriting authoritative IFC drawings or specifications.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Dict, Iterable, List, Optional, Set, Tuple


class DocClass(IntEnum):
    """Project-configurable base authority rank."""

    EMAIL_INFORMAL = 10
    MEETING_MINUTES = 15
    SUBMITTAL = 20
    BASE_SPEC = 30
    BASE_DRAWING = 30
    RFI_OFFICIAL = 40
    ADDENDUM = 50
    CHANGE_ORDER = 60


class LifecycleStatus(IntEnum):
    VOID = 0
    DRAFT = 10
    FOR_REVIEW = 20
    IFB = 30
    IFC = 40
    AS_BUILT = 50


class Opacity(str, Enum):
    OPAQUE_FULL = "opaque_full"
    OPAQUE_DELTA = "opaque_delta"
    TRANSLUCENT = "translucent"


DEFAULT_AUTH_DAG: Dict[DocClass, Set[DocClass]] = {
    DocClass.CHANGE_ORDER: {
        DocClass.ADDENDUM,
        DocClass.RFI_OFFICIAL,
        DocClass.BASE_SPEC,
        DocClass.BASE_DRAWING,
        DocClass.SUBMITTAL,
        DocClass.MEETING_MINUTES,
        DocClass.EMAIL_INFORMAL,
    },
    DocClass.ADDENDUM: {
        DocClass.RFI_OFFICIAL,
        DocClass.BASE_SPEC,
        DocClass.BASE_DRAWING,
        DocClass.SUBMITTAL,
        DocClass.MEETING_MINUTES,
        DocClass.EMAIL_INFORMAL,
    },
    DocClass.RFI_OFFICIAL: {
        DocClass.BASE_SPEC,
        DocClass.BASE_DRAWING,
        DocClass.SUBMITTAL,
        DocClass.MEETING_MINUTES,
        DocClass.EMAIL_INFORMAL,
    },
    DocClass.BASE_SPEC: {
        DocClass.SUBMITTAL,
        DocClass.MEETING_MINUTES,
        DocClass.EMAIL_INFORMAL,
    },
    DocClass.BASE_DRAWING: {
        DocClass.SUBMITTAL,
        DocClass.MEETING_MINUTES,
        DocClass.EMAIL_INFORMAL,
    },
    DocClass.SUBMITTAL: {DocClass.MEETING_MINUTES, DocClass.EMAIL_INFORMAL},
    DocClass.MEETING_MINUTES: {DocClass.EMAIL_INFORMAL},
    DocClass.EMAIL_INFORMAL: set(),
}


# Canonical scope coordinate regexes (Equivalence Transformation T4: Identifier Quotient)
CSI_RE = re.compile(
    r"\b(?:Section\s*)?(\d{2})[\s.-]?(\d{2})[\s.-]?(\d{2})(?:\s*(?:Part|§)\s*([\d.A-Za-z]+))?\b",
    re.I,
)
SHEET_RE = re.compile(r"\b([A-Z]{1,2})[-.\s]?(\d{3}[A-Z]?)\b")
DETAIL_RE = re.compile(r"\b(\d{1,2})\s*/\s*([A-Z]{1,2}[-]?\d{3}[A-Z]?)\b")
EQUIP_RE = re.compile(
    r"\b(AHU|RTU|VAV|PUMP|XFMR|PANEL|MDP|CHW|CT|GEN|UPS|ATS)[-\s]?(\d{1,3}[A-Z]?)\b",
    re.I,
)
REV_RE = re.compile(r"\bRev(?:ision)?\.?\s*([A-Z]|\d{1,2})\b", re.I)
SUPER_RE = re.compile(
    r"\b(?:supersedes|replaces|voids|deletes\s+and\s+replaces|modifies)\s+([^.;\n]{3,80})",
    re.I,
)


def normalize_rev(rev_str: str) -> Tuple[int, int]:
    """Map alpha pre-issue revs (A, B, C) strictly below numeric IFC revs (0, 1, 2)."""
    tok = rev_str.strip()
    if tok.isalpha():
        return (0, ord(tok[0].upper()) - ord("A") + 1)
    try:
        return (1, int(tok))
    except ValueError:
        return (0, 0)


def canonicalize_scope_keys(text: str, default_scopes: Iterable[str] = ()) -> frozenset[str]:
    """T4 Identifier Quotient: collapse raw references into canonical scope atoms."""
    keys: Set[str] = {s.strip().upper() for s in default_scopes if s and s.strip()}
    for m in CSI_RE.finditer(text):
        base = f"CSI:{m.group(1)}{m.group(2)}{m.group(3)}"
        keys.add(f"{base}:{m.group(4).upper()}" if m.group(4) else base)
    for m in DETAIL_RE.finditer(text):
        sheet = m.group(2).upper().replace("-", "")
        if len(sheet) >= 4:
            sheet = f"{sheet[:-3]}-{sheet[-3:]}"
        keys.add(f"DETAIL:{m.group(1)}/{sheet}")
    for m in SHEET_RE.finditer(text):
        keys.add(f"SHEET:{m.group(1).upper()}-{m.group(2).upper()}")
    for m in EQUIP_RE.finditer(text):
        keys.add(f"EQUIP:{m.group(1).upper()}-{m.group(2).upper()}")
    return frozenset(keys)


def assign_opacity(doc_class: DocClass, status: LifecycleStatus) -> Opacity:
    if status in (LifecycleStatus.VOID, LifecycleStatus.DRAFT) or doc_class in (
        DocClass.EMAIL_INFORMAL,
        DocClass.MEETING_MINUTES,
        DocClass.SUBMITTAL,
    ):
        return Opacity.TRANSLUCENT
    if doc_class in (DocClass.ADDENDUM, DocClass.CHANGE_ORDER, DocClass.RFI_OFFICIAL):
        return Opacity.OPAQUE_DELTA
    return Opacity.OPAQUE_FULL


@dataclass(frozen=True)
class SpanRecord:
    span_id: str
    doc_id: str
    file_path: str
    doc_class: DocClass
    status: LifecycleStatus
    rev_tuple: Tuple[int, int]
    effective_ts: int
    opacity: Opacity
    scope_keys: frozenset[str]
    explicit_targets: frozenset[str] = frozenset()
    text: str = ""
    char_range: Tuple[int, int] = (0, 0)


@dataclass
class ZBufferCell:
    scope_key: str
    frontier: List[SpanRecord] = field(default_factory=list)
    occluded: List[Tuple[SpanRecord, str]] = field(default_factory=list)
    conflict_type: Optional[str] = None


@dataclass
class ZBSOResult:
    active_spans: List[Dict[str, object]]
    cold_archive: List[Dict[str, object]]
    conflict_frontier: List[ZBufferCell]
    circular_anomalies: List[List[str]]
    zbuffer: Dict[str, ZBufferCell]


def tarjan_scc(graph: Dict[str, Set[str]]) -> List[List[str]]:
    """Find strongly connected components to quarantine illegal circular references."""
    index = 0
    stack: List[str] = []
    on_stack: Set[str] = set()
    indices: Dict[str, int] = {}
    lowlink: Dict[str, int] = {}
    sccs: List[List[str]] = []

    nodes = set(graph.keys())
    for targets in graph.values():
        nodes.update(targets)

    def strongconnect(v: str) -> None:
        nonlocal index
        indices[v] = index
        lowlink[v] = index
        index += 1
        stack.append(v)
        on_stack.add(v)
        for w in sorted(graph.get(v, set())):
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            comp: List[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            sccs.append(comp)

    for node in sorted(nodes):
        if node not in indices:
            strongconnect(node)
    return sccs


def build_cycle_safe_closure(spans: List[SpanRecord]) -> Tuple[Dict[str, Set[str]], List[List[str]]]:
    """Build transitive explicit-supersession closure after stripping circular SCCs."""
    raw_graph: Dict[str, Set[str]] = defaultdict(set)
    for sp in spans:
        for tgt in sp.explicit_targets:
            if tgt != sp.span_id:
                raw_graph[sp.span_id].add(tgt)

    sccs = tarjan_scc(raw_graph)
    cycles = [sorted(c) for c in sccs if len(c) > 1]
    cycle_nodes = {n for c in cycles for n in c}

    dag: Dict[str, Set[str]] = defaultdict(set)
    for src, tgts in raw_graph.items():
        if src in cycle_nodes:
            continue
        dag[src] = {t for t in tgts if t not in cycle_nodes}

    closure: Dict[str, Set[str]] = {}
    for src in dag:
        visited: Set[str] = set()
        stack = list(dag[src])
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            stack.extend(dag.get(cur, set()))
        closure[src] = visited
    return closure, cycles


def dominates(
    e2: SpanRecord,
    e1: SpanRecord,
    explicit_closure: Dict[str, Set[str]],
    auth_dag: Dict[DocClass, Set[DocClass]] = DEFAULT_AUTH_DAG,
) -> bool:
    """Return True iff e1 < e2 in the revision precedence partial order."""
    if e2.span_id == e1.span_id:
        return False
    if e2.opacity == Opacity.TRANSLUCENT:
        return False

    # Rule 1: Explicit supersession lineage
    closed = explicit_closure.get(e2.span_id, set())
    if e1.span_id in closed or e1.doc_id in closed:
        return True

    # Rule 2: Same-artifact revision progression
    if e1.doc_id == e2.doc_id:
        return (e1.status, e1.rev_tuple, e1.effective_ts) < (
            e2.status,
            e2.rev_tuple,
            e2.effective_ts,
        )

    # Rule 3: Strict contractual authority dominance with non-retroactive time guard
    if e1.doc_class in auth_dag.get(e2.doc_class, set()):
        return e2.effective_ts >= e1.effective_ts

    # Rule 4: Same ordered modification-instrument class, strictly newer issue date
    if e1.doc_class == e2.doc_class and e2.doc_class in {
        DocClass.ADDENDUM,
        DocClass.CHANGE_ORDER,
        DocClass.RFI_OFFICIAL,
    }:
        return e2.effective_ts > e1.effective_ts

    return False


def run_zbso(
    spans: List[SpanRecord],
    auth_dag: Dict[DocClass, Set[DocClass]] = DEFAULT_AUTH_DAG,
) -> ZBSOResult:
    """Execute Z-Buffer Scope Occlusion (T1-T5) over a workspace of SpanRecords."""
    valid_spans = [sp for sp in spans if sp.status != LifecycleStatus.VOID]
    explicit_closure, cycles = build_cycle_safe_closure(valid_spans)

    grid: Dict[str, List[SpanRecord]] = defaultdict(list)
    for sp in valid_spans:
        for k in sp.scope_keys:
            grid[k].append(sp)

    zbuffer: Dict[str, ZBufferCell] = {}
    occluded_scopes_by_span: Dict[str, Set[str]] = defaultdict(set)

    for k, candidates in grid.items():
        ordered = sorted(
            candidates,
            key=lambda s: (
                s.opacity != Opacity.TRANSLUCENT,
                int(s.doc_class),
                int(s.status),
                s.rev_tuple,
                s.effective_ts,
                s.span_id,
            ),
            reverse=True,
        )
        cell = ZBufferCell(scope_key=k)
        for cand in ordered:
            killer = next((w for w in cell.frontier if dominates(w, cand, explicit_closure, auth_dag)), None)
            if killer is not None:
                cell.occluded.append((cand, killer.span_id))
                occluded_scopes_by_span[cand.span_id].add(k)
            else:
                still_alive: List[SpanRecord] = []
                for w in cell.frontier:
                    if dominates(cand, w, explicit_closure, auth_dag):
                        cell.occluded.append((w, cand.span_id))
                        occluded_scopes_by_span[w.span_id].add(k)
                    else:
                        still_alive.append(w)
                still_alive.append(cand)
                cell.frontier = still_alive

        if len(cell.frontier) > 1:
            opacities = {s.opacity for s in cell.frontier}
            if Opacity.TRANSLUCENT in opacities:
                cell.conflict_type = "ADVISORY_DRIFT"
            elif len({s.doc_class for s in cell.frontier}) > 1:
                cell.conflict_type = "AUTHORITY_CLASH"
            else:
                cell.conflict_type = "PEER_CONFLICT"
        zbuffer[k] = cell

    active_spans: List[Dict[str, object]] = []
    cold_archive: List[Dict[str, object]] = []
    for sp in valid_spans:
        dead = occluded_scopes_by_span.get(sp.span_id, set())
        if sp.scope_keys and dead >= sp.scope_keys:
            # T2 Full Absorption
            cold_archive.append({"span": sp, "occluded_scopes": sorted(dead), "reason": "T2_FULL_ABSORPTION"})
        elif dead:
            # T3 Residual Scope Splitting
            remaining = sorted(sp.scope_keys - dead)
            active_spans.append({"span": sp, "active_scopes": remaining, "occluded_scopes": sorted(dead)})
            cold_archive.append({"span": sp, "occluded_scopes": sorted(dead), "reason": "T3_PARTIAL_SPLIT"})
        else:
            active_spans.append({"span": sp, "active_scopes": sorted(sp.scope_keys), "occluded_scopes": []})

    conflict_frontier = [c for c in zbuffer.values() if c.conflict_type is not None]
    return ZBSOResult(
        active_spans=active_spans,
        cold_archive=cold_archive,
        conflict_frontier=conflict_frontier,
        circular_anomalies=cycles,
        zbuffer=zbuffer,
    )
