"""Lightweight CLI entrypoint for running PLE verification inside the task container.

Because the Harbor serve container is constrained to 4 GB RAM / 2 CPUs / read-only
rootfs while the task container has 4-12 GB RAM, heavy parsing, solving, and
auditing can be executed inside the task container via `session.exec` using:
    python3 -m ple_engine.container_cli <subcommand> ...
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import tarfile
from pathlib import Path
from typing import Any

MAX_STDOUT_CHARS = 5_500


def _emit_json(payload: dict[str, Any], cmd_name: str, exit_code: int = 0) -> int:
    raw = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    if len(raw) > MAX_STDOUT_CHARS:
        out_dir = Path("/tmp/.ple_out")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"{cmd_name}.json"
        out_file.write_text(raw, encoding="utf-8")
        stub = {
            "truncated": True,
            "full_output_path": str(out_file),
            "total_chars": len(raw),
            "summary": {k: payload[k] for k in ("passed", "feasible", "n_files", "n_failed", "blocker_count") if k in payload},
            "head": raw[:2000],
        }
        print(json.dumps(stub, ensure_ascii=False, indent=2))
    else:
        print(raw)
    return exit_code


def cmd_manifest(args: argparse.Namespace) -> int:
    from ple_engine.pre.manifest import build_corpus_manifest

    manifest = build_corpus_manifest(Path(args.root))
    return _emit_json(manifest, "manifest", 0)


def cmd_deliverables(args: argparse.Namespace) -> int:
    from ple_engine.pre.deliverables import parse_deliverable_spec, run_preflight_deliverable_gate

    prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    spec = parse_deliverable_spec(prompt, workspace_root=args.workspace)
    res = run_preflight_deliverable_gate(spec, base_dir=Path(args.workspace))
    return _emit_json(res.to_dict(), "deliverables", 0 if res.passed else 2)


def cmd_lvs(args: argparse.Namespace) -> int:
    from ple_engine.post.lvs_checker import LVSIsomorphismChecker, LVSSSAVariable

    raw_ledger = json.loads(Path(args.ledger).read_text(encoding="utf-8"))
    vars_list = [
        LVSSSAVariable(
            var_id=v["var_id"],
            terminal_version=int(v.get("terminal_version", 1)),
            terminal_value=float(v["terminal_value"]),
            aliases=tuple(v.get("aliases", (v["var_id"],))),
            unit=str(v.get("unit", "")),
            superseded_values=tuple(float(x) for x in v.get("superseded_values", ())),
            rel_tol=float(v.get("rel_tol", 1e-3)),
            required=bool(v.get("required", True)),
        )
        for v in raw_ledger
    ]
    checker = LVSIsomorphismChecker(vars_list)
    res = checker.check_directory(Path(args.output_dir))
    payload = {
        "passed": res["passed"],
        "total_observations": res["total_observations"],
        "matched_ssa_vars": res["matched_ssa_vars"],
        "n_violations": len(res["violations"]),
        "violations": [
            {
                "constraint_id": v.constraint_id,
                "category": v.category,
                "file": v.file,
                "location": v.location,
                "observed": v.observed_value,
                "expected": v.expected_value,
            }
            for v in res["violations"]
        ],
    }
    return _emit_json(payload, "lvs", 0 if res["passed"] else 2)


def build_task_container_sync_script(repo_root: Path, target_dir: str = "/tmp/.ple_toolkit") -> str:
    """Bundle pure-Python `ple_engine` into a single base64 tar.gz shell command."""
    buf = io.BytesIO()
    pkg_dir = Path(repo_root) / "ple_engine"
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for py_file in sorted(pkg_dir.rglob("*.py")):
            if "__pycache__" in py_file.parts:
                continue
            arcname = py_file.relative_to(repo_root).as_posix()
            tf.add(py_file, arcname=arcname)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return (
        f"mkdir -p {target_dir} && "
        f"python3 -c \"import base64,io,tarfile; "
        f"tarfile.open(fileobj=io.BytesIO(base64.b64decode('{b64}')),mode='r:gz').extractall('{target_dir}')\""
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ple_engine.container_cli")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_man = sub.add_parser("manifest")
    p_man.add_argument("--root", required=True)
    p_man.set_defaults(func=cmd_manifest)

    p_del = sub.add_parser("deliverables")
    p_del.add_argument("--prompt-file", required=True)
    p_del.add_argument("--workspace", default="/app")
    p_del.set_defaults(func=cmd_deliverables)

    p_lvs = sub.add_parser("lvs-check")
    p_lvs.add_argument("--ledger", required=True)
    p_lvs.add_argument("--output-dir", required=True)
    p_lvs.set_defaults(func=cmd_lvs)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
