"""Post-Processing LVS Parity, Streaming CAD/BIM/PDF Integrity, SQLite WAL MCP Ledger & Monotonic Pareto Arbitrator.

Pure Python standard library only (container-safe under 4 GB RAM, 2 CPU, read-only /opt/harness).

Components:
1. Exact Rounding-Interval Parity (`check_numeric_parity`):
   - Uses `Decimal` + `Fraction` to handle arbitrary precision and positive exponents (e.g., `1.23e4`).
   - 2-tier rounding: `<= 0.5 ULP` -> PASS, `<= 1.0 ULP` -> CHAIN_ROUNDING_WARN, `> 1.0 ULP` -> FAIL.
   - `KNOWN_SCALE_TRAPS` (10^3, 10^-3, 10^2, 10^-2, 25.4, 0.3048, etc.) detected via interval containment,
     with zero-division guard and affine temperature exclusion.
2. Streaming Lightweight Artifact Inspectors:
   - `inspect_dxf_dimensions`: Streaming 2-line ASCII DXF scan detecting overridden `DIMENSION` text
     (ignoring `<>` actual-measurement placeholders) vs group-42 measured values.
   - `inspect_ifc_integrity`: Streaming STEP state machine skipping comments/strings to detect
     dangling `#ID` references and missing `IFCPROJECT -> IFCUNITASSIGNMENT` reachability.
   - `inspect_pdf_integrity`: Validates `%PDF-` header, trailing `%%EOF`, `/Encrypt` opaque flag,
     and bounded `zlib` `/FlateDecode` stream decompression (ZIP/deflate-bomb safe).
3. `MCPLedger` (SQLite WAL in writable dir):
   - Records idempotency keys and RAW SHA-256 hashes of all referenced artifacts before external
     MCP side effects; blocks stale dispatch if any artifact changed on disk (`RAW_STALE_EXTERNAL_REF`).
4. `MonotonicParetoArbitrator`:
   - Enforces Phase-Split (rejects rollback override if irreversible `VERIFIED` external MCP actions exist)
     and accepts candidate updates iff all objective axes are non-degrading and >= 1 strictly improves.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import time
import zlib
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence


# ---------------------------------------------------------------------------
# 1. Exact Fraction/Decimal Rounding-Interval Parity & KNOWN_SCALE_TRAPS
# ---------------------------------------------------------------------------

KNOWN_SCALE_TRAPS: dict[str, Fraction] = {
    "kilo_vs_base (1e3)": Fraction(1000, 1),
    "base_vs_kilo (1e-3)": Fraction(1, 1000),
    "mega_vs_kilo (1e3)": Fraction(1000, 1),
    "mega_vs_base (1e6)": Fraction(1_000_000, 1),
    "base_vs_mega (1e-6)": Fraction(1, 1_000_000),
    "bar_vs_kPa (1e2)": Fraction(100, 1),
    "kPa_vs_bar (1e-2)": Fraction(1, 100),
    "cm_vs_m (1e-2)": Fraction(1, 100),
    "m_vs_cm (1e2)": Fraction(100, 1),
    "inch_vs_mm (25.4)": Fraction(254, 10),
    "mm_vs_inch (1/25.4)": Fraction(10, 254),
    "ft_vs_m (0.3048)": Fraction(3048, 10000),
    "m_vs_ft (1/0.3048)": Fraction(10000, 3048),
    "psi_vs_kPa (6.894757)": Fraction(6894757, 1_000_000),
    "percent_vs_fraction (1e2)": Fraction(100, 1),
    "fraction_vs_percent (1e-2)": Fraction(1, 100),
}

_AFFINE_TEMP_UNITS = frozenset({"c", "°c", "degc", "celsius", "f", "°f", "degf", "fahrenheit"})


@dataclass(frozen=True, slots=True)
class ParityCheckResult:
    status: str  # "PASS", "CHAIN_ROUNDING_WARN", "UNIT_SCALE_DRIFT", "NUMERIC_PARITY_FAIL"
    source_value: str
    derived_value: str
    detail: str
    detected_trap: str | None = None


def _normalize_numeric_str(raw: str | int | float | Decimal) -> str:
    if isinstance(raw, (int, float, Decimal)):
        return str(raw)
    s = str(raw).strip()
    s = s.replace(",", "").replace("_", "").replace("\u2212", "-").replace("\u2013", "-")
    return s


def _parse_decimal_and_ulp(raw: str | int | float | Decimal) -> tuple[Fraction, Fraction]:
    """Return exact (Fraction value, Fraction 1-ULP step) preserving scientific notation exponents."""
    s = _normalize_numeric_str(raw)
    try:
        dec = Decimal(s)
    except InvalidOperation as exc:
        raise ValueError(f"Invalid numeric literal: {raw!r}") from exc
    if not dec.is_finite():
        raise ValueError(f"Non-finite numeric literal: {raw!r}")
    # Normalize -0.0 to 0
    if dec == 0:
        dec = Decimal(0).scaleb(dec.as_tuple().exponent)
    exp = dec.as_tuple().exponent
    assert isinstance(exp, int)
    ulp = Fraction(10, 1) ** exp if exp >= 0 else Fraction(1, 10 ** (-exp))
    return Fraction(dec), ulp


def check_numeric_parity(
    source_raw: str | int | float | Decimal,
    derived_raw: str | int | float | Decimal,
    *,
    unit: str = "",
    abs_zero_eps: float = 1e-9,
    is_delta_temperature: bool = False,
) -> ParityCheckResult:
    """Verify whether `derived_raw` is a valid rounded representation of `source_raw`."""
    src_str = _normalize_numeric_str(source_raw)
    der_str = _normalize_numeric_str(derived_raw)
    x, _ = _parse_decimal_and_ulp(src_str)
    y, ulp_y = _parse_decimal_and_ulp(der_str)
    half_ulp = ulp_y / 2
    diff = abs(x - y)

    if diff <= half_ulp or (x == 0 and abs(float(y)) <= abs_zero_eps) or (y == 0 and abs(float(x)) <= abs_zero_eps):
        return ParityCheckResult("PASS", src_str, der_str, "Within +/-0.5 ULP exact rounding interval.")
    if diff <= ulp_y:
        return ParityCheckResult(
            "CHAIN_ROUNDING_WARN",
            src_str,
            der_str,
            f"Within +/-1.0 ULP (possible multi-stage rounding drift: |{float(x - y):.6g}| <= {float(ulp_y):.6g}).",
        )

    # Check KNOWN_SCALE_TRAPS via interval containment (skip for affine temperatures or zero)
    u_low = unit.strip().lower()
    is_affine_temp = (u_low in _AFFINE_TEMP_UNITS) and not is_delta_temperature
    if not is_affine_temp and x != 0:
        for trap_name, factor in KNOWN_SCALE_TRAPS.items():
            scaled = x * factor
            # Allow max(ulp_y, 0.5% relative tolerance for non-decimal imperial conversions)
            tol = max(ulp_y, abs(scaled) * Fraction(5, 1000))
            if abs(scaled - y) <= tol:
                return ParityCheckResult(
                    "UNIT_SCALE_DRIFT",
                    src_str,
                    der_str,
                    f"Matches known unit/scale trap {trap_name}: {src_str} vs {der_str}.",
                    detected_trap=trap_name,
                )

    return ParityCheckResult(
        "NUMERIC_PARITY_FAIL",
        src_str,
        der_str,
        f"Parity mismatch: source={src_str}, derived={der_str}, diff={float(diff):.6g} > 1 ULP ({float(ulp_y):.6g}).",
    )


# ---------------------------------------------------------------------------
# 2. Streaming DXF, IFC, and PDF Lightweight Inspectors
# ---------------------------------------------------------------------------

_MTEXT_CTRL_RE = re.compile(r"\\[A-Za-z][^;]*;|[{}]")
_DIM_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


@dataclass(slots=True)
class ArtifactInspection:
    path: str
    kind: str
    status: str  # "PASS", "FAIL", "OPAQUE"
    issues: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


def inspect_dxf_dimensions(path: str | Path, rel_tol: float = 0.01, max_entities: int = 500_000) -> ArtifactInspection:
    """Streaming ASCII DXF check for DIMENSION text overrides diverging from group-42 actuals."""
    p = Path(path)
    if not p.exists():
        return ArtifactInspection(str(p), "dxf", "FAIL", ["File does not exist"])
    with p.open("rb") as fb:
        head = fb.read(32)
    if head.startswith(b"AutoCAD Binary DXF"):
        return ArtifactInspection(str(p), "dxf", "OPAQUE", ["Binary DXF is opaque to text inspection"])

    issues: list[str] = []
    dim_count = 0
    override_mismatches = 0
    in_dim = False
    dim_text: str | None = None
    dim_actual: float | None = None
    entity_count = 0

    def _flush_dim() -> None:
        nonlocal dim_count, override_mismatches
        if not in_dim:
            return
        dim_count += 1
        if dim_text is None:
            return
        # `<>` means CAD uses actual measured value (not an override)
        if "<>" in dim_text:
            return
        cleaned = _MTEXT_CTRL_RE.sub("", dim_text).strip()
        m = _DIM_NUM_RE.search(cleaned)
        if m and dim_actual is not None:
            override_val = float(m.group(0))
            denom = max(1e-6, abs(dim_actual))
            if abs(override_val - dim_actual) / denom > rel_tol:
                override_mismatches += 1
                if len(issues) < 25:
                    issues.append(
                        f"DIMENSION override mismatch: text={cleaned!r} ({override_val}) vs actual={dim_actual:.4g}"
                    )

    with p.open("r", encoding="utf-8", errors="replace") as f:
        while entity_count < max_entities:
            code_line = f.readline()
            if not code_line:
                break
            val_line = f.readline()
            if not val_line:
                break
            code = code_line.strip()
            val = val_line.strip()
            if code == "0":
                _flush_dim()
                entity_count += 1
                in_dim = (val == "DIMENSION")
                dim_text = None
                dim_actual = None
            elif in_dim:
                if code == "1":
                    dim_text = val
                elif code == "42":
                    try:
                        dim_actual = float(val)
                    except ValueError:
                        pass
    _flush_dim()
    status = "FAIL" if override_mismatches > 0 else "PASS"
    return ArtifactInspection(
        str(p),
        "dxf",
        status,
        issues,
        {"dimensions": dim_count, "override_mismatches": override_mismatches},
    )


_IFC_REF_RE = re.compile(r"#(\d+)")


def inspect_ifc_integrity(path: str | Path, max_entities: int = 500_000) -> ArtifactInspection:
    """Streaming ISO 10303-21 IFC check for dangling #IDs and IFCPROJECT->IFCUNITASSIGNMENT."""
    p = Path(path)
    if not p.exists():
        return ArtifactInspection(str(p), "ifc", "FAIL", ["File does not exist"])

    defined_ids: set[int] = set()
    referenced_ids: set[int] = set()
    unit_assignment_ids: set[int] = set()
    project_refs: set[int] = set()
    entity_count = 0

    buf: list[str] = []
    in_str = False
    in_comment = False

    def _process_record(rec: str) -> None:
        nonlocal entity_count
        rec = rec.strip()
        if not rec.startswith("#"):
            return
        eq = rec.find("=")
        if eq == -1:
            return
        lhs = rec[1:eq].strip()
        if not lhs.isdigit():
            return
        eid = int(lhs)
        defined_ids.add(eid)
        entity_count += 1
        rhs = rec[eq + 1 :].strip()
        upper_rhs = rhs.upper()
        # Strip single-quoted string literals before scanning #ID references
        stripped = re.sub(r"'(?:''|[^'])*'", "''", rhs)
        refs = {int(m.group(1)) for m in _IFC_REF_RE.finditer(stripped)}
        referenced_ids.update(refs)
        if upper_rhs.startswith("IFCUNITASSIGNMENT"):
            unit_assignment_ids.add(eid)
        elif upper_rhs.startswith("IFCPROJECT"):
            project_refs.update(refs)

    with p.open("r", encoding="utf-8", errors="replace") as f:
        while entity_count < max_entities:
            chunk = f.read(65536)
            if not chunk:
                break
            i, n = 0, len(chunk)
            while i < n:
                ch = chunk[i]
                nxt = chunk[i + 1] if i + 1 < n else ""
                if in_comment:
                    if ch == "*" and nxt == "/":
                        in_comment = False
                        i += 2
                        continue
                    i += 1
                    continue
                if in_str:
                    buf.append(ch)
                    if ch == "'":
                        if nxt == "'":
                            buf.append(nxt)
                            i += 2
                            continue
                        in_str = False
                    i += 1
                    continue
                if ch == "/" and nxt == "*":
                    in_comment = True
                    i += 2
                    continue
                if ch == "'":
                    in_str = True
                    buf.append(ch)
                    i += 1
                    continue
                if ch == ";":
                    _process_record("".join(buf))
                    buf.clear()
                    if entity_count >= max_entities:
                        break
                    i += 1
                    continue
                buf.append(ch)
                i += 1

    issues: list[str] = []
    dangling = sorted(referenced_ids - defined_ids)
    if dangling:
        issues.append(f"IFC dangling references ({len(dangling)}): {dangling[:10]}")
    if defined_ids and not (project_refs & unit_assignment_ids):
        issues.append("IFC_UNIT_UNASSIGNED: IFCPROJECT does not reference an IFCUNITASSIGNMENT")
    status = "FAIL" if issues else "PASS"
    return ArtifactInspection(
        str(p),
        "ifc",
        status,
        issues,
        {"entities": entity_count, "dangling_count": len(dangling), "unit_assignments": len(unit_assignment_ids)},
    )


def inspect_pdf_integrity(path: str | Path, max_stream_bytes: int = 16 * 1024 * 1024) -> ArtifactInspection:
    """Lightweight PDF integrity check (%PDF-, %%EOF, /Encrypt, bounded FlateDecode)."""
    p = Path(path)
    if not p.exists():
        return ArtifactInspection(str(p), "pdf", "FAIL", ["File does not exist"])
    size = p.stat().st_size
    if size == 0:
        return ArtifactInspection(str(p), "pdf", "FAIL", ["Empty 0-byte PDF"])

    issues: list[str] = []
    with p.open("rb") as f:
        header = f.read(16)
        if not header.startswith(b"%PDF-"):
            return ArtifactInspection(str(p), "pdf", "FAIL", ["Missing %PDF- header"])
        f.seek(max(0, size - 1024))
        tail = f.read(1024)
        if b"%%EOF" not in tail:
            issues.append("Missing %%EOF trailer within last 1024 bytes")

        # Read up to 16 MB for encryption & FlateDecode sanity
        f.seek(0)
        data = f.read(min(size, max_stream_bytes))

    if b"/Encrypt" in data:
        return ArtifactInspection(str(p), "pdf", "OPAQUE", ["Encrypted PDF is opaque"])

    flate_checked = 0
    flate_errors = 0
    idx = 0
    while True:
        pos = data.find(b"stream", idx)
        if pos == -1 or flate_checked >= 64:
            break
        end_pos = data.find(b"endstream", pos + 6)
        if end_pos == -1:
            break
        dict_window = data[max(0, pos - 256) : pos]
        if b"/FlateDecode" in dict_window:
            raw_stream = data[pos + 6 : end_pos]
            if raw_stream.startswith(b"\r\n"):
                raw_stream = raw_stream[2:]
            elif raw_stream.startswith((b"\n", b"\r")):
                raw_stream = raw_stream[1:]
            raw_stream = raw_stream.rstrip(b"\r\n")
            flate_checked += 1
            try:
                dec = zlib.decompressobj()
                dec.decompress(raw_stream, 2 * 1024 * 1024)
            except zlib.error as exc:
                flate_errors += 1
                if len(issues) < 10:
                    issues.append(f"Corrupt FlateDecode stream #{flate_checked}: {exc}")
        idx = end_pos + 9

    status = "FAIL" if issues else "PASS"
    return ArtifactInspection(
        str(p),
        "pdf",
        status,
        issues,
        {"size_bytes": size, "flate_checked": flate_checked, "flate_errors": flate_errors},
    )


# ---------------------------------------------------------------------------
# 3. SQLite WAL MCPLedger (Idempotency + RAW Artifact SHA-256 Pinning)
# ---------------------------------------------------------------------------


def _sha256_streaming(path: Path) -> str:
    if not path.exists():
        return "MISSING"
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


class MCPLedger:
    """Transactional SQLite WAL ledger for external MCP actions with RAW SHA-256 pinning."""

    def __init__(self, db_path: str | Path = "/tmp/.ple_mcp_ledger/mcp_ledger.sqlite3") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=FULL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS mcp_ops (
                    idempotency_key TEXT PRIMARY KEY,
                    tool_name TEXT NOT NULL,
                    arg_sha256 TEXT NOT NULL,
                    artifact_hashes_json TEXT NOT NULL,
                    state TEXT NOT NULL,
                    result_summary TEXT DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )

    def plan_action(
        self,
        idempotency_key: str,
        tool_name: str,
        arguments: Mapping[str, Any],
        referenced_artifacts: Sequence[str | Path],
    ) -> tuple[bool, str, dict[str, str]]:
        """Pin current artifact SHA-256s before dispatch. Blocks duplicate VERIFIED actions."""
        arg_sha = hashlib.sha256(json.dumps(arguments, sort_keys=True, default=str).encode("utf-8")).hexdigest()
        hashes = {str(Path(p).resolve()): _sha256_streaming(Path(p)) for p in referenced_artifacts}
        now = time.time()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT state, arg_sha256 FROM mcp_ops WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if row is not None:
                prev_state, prev_arg_sha = row
                if prev_state == "VERIFIED":
                    return False, f"DUPLICATE_BLOCKED: {idempotency_key} already VERIFIED.", hashes
                if prev_arg_sha != arg_sha:
                    return False, f"IDEMPOTENCY_CONFLICT: {idempotency_key} arguments changed.", hashes
            conn.execute(
                """
                INSERT OR REPLACE INTO mcp_ops
                (idempotency_key, tool_name, arg_sha256, artifact_hashes_json, state, created_at, updated_at)
                VALUES (?, ?, ?, ?, 'PLANNED', ?, ?)
                """,
                (idempotency_key, tool_name, arg_sha, json.dumps(hashes, sort_keys=True), now, now),
            )
        return True, "PLANNED", hashes

    def mark_verified(self, idempotency_key: str, result_summary: str = "") -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE mcp_ops SET state='VERIFIED', result_summary=?, updated_at=? WHERE idempotency_key=?",
                (result_summary[:1000], time.time(), idempotency_key),
            )

    def check_raw_parity(self) -> tuple[bool, list[str]]:
        """Verify no referenced artifact mutated on disk after a VERIFIED/PLANNED MCP action."""
        stale: list[str] = []
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT idempotency_key, tool_name, artifact_hashes_json FROM mcp_ops WHERE state IN ('PLANNED', 'VERIFIED')"
            ).fetchall()
        for key, tool, hashes_json in rows:
            pinned: dict[str, str] = json.loads(hashes_json)
            for path_str, expected_sha in pinned.items():
                actual_sha = _sha256_streaming(Path(path_str))
                if actual_sha != expected_sha:
                    stale.append(f"RAW_STALE_EXTERNAL_REF: {key} ({tool}) pinned {path_str}={expected_sha[:10]} != {actual_sha[:10]}")
        return (len(stale) == 0), stale

    def has_verified_external_actions(self) -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM mcp_ops WHERE state='VERIFIED'").fetchone()
        return bool(row and row[0] > 0)


# ---------------------------------------------------------------------------
# 4. Monotonic Pareto Arbitrator
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ArbitrationDecision:
    action: str  # "ACCEPT", "ROLLBACK", "HELD_COMPENSATION_REQUIRED"
    reason: str
    new_best: tuple[float, ...] | None = None


class MonotonicParetoArbitrator:
    """Enforces strict Pareto non-degradation and Phase-Split protection for MCP side effects."""

    def __init__(self, mcp_ledger: MCPLedger | None = None) -> None:
        self.mcp_ledger = mcp_ledger
        self.best_vector: tuple[float, ...] | None = None

    def evaluate_candidate(
        self,
        preflight_exit_code: int,
        objective_vector: Sequence[float],
    ) -> ArbitrationDecision:
        vec = tuple(float(v) for v in objective_vector)
        has_ext = self.mcp_ledger.has_verified_external_actions() if self.mcp_ledger is not None else False

        if preflight_exit_code != 0:
            if has_ext:
                return ArbitrationDecision(
                    "HELD_COMPENSATION_REQUIRED",
                    f"Preflight failed (exit={preflight_exit_code}) after VERIFIED external MCP action; manual compensation required.",
                    self.best_vector,
                )
            return ArbitrationDecision(
                "ROLLBACK",
                f"Preflight gate failed (exit={preflight_exit_code}); rolling back to previous BVI.",
                self.best_vector,
            )

        if self.best_vector is None:
            self.best_vector = vec
            return ArbitrationDecision("ACCEPT", "Initial verified Pareto baseline accepted.", vec)

        if len(vec) != len(self.best_vector):
            return ArbitrationDecision("ROLLBACK", "Objective vector dimensionality mismatch.", self.best_vector)

        non_degrading = all(a >= b - 1e-12 for a, b in zip(vec, self.best_vector))
        strictly_better = any(a > b + 1e-12 for a, b in zip(vec, self.best_vector))

        if non_degrading and strictly_better:
            self.best_vector = vec
            return ArbitrationDecision("ACCEPT", "Strict Pareto improvement accepted.", vec)

        if has_ext:
            return ArbitrationDecision(
                "HELD_COMPENSATION_REQUIRED",
                "Pareto regression detected after VERIFIED external MCP action; halting auto-retry.",
                self.best_vector,
            )
        return ArbitrationDecision("ROLLBACK", "Candidate degraded or failed to improve Pareto frontier.", self.best_vector)
