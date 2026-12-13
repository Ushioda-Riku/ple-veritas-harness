"""PLEBench Serve Protocol v1 WebSocket Server Entry Point for Veritas Harness."""

from __future__ import annotations

import os
import sys

import taskbridge
from harness import VeritasHarness


async def solve(session: taskbridge.Session) -> str:
    """Solve one PLE task session and return the final message for grading."""
    model = os.environ.get("MODEL_NAME", "unknown")
    print(
        f"ple-veritas-harness: workdir={session.workdir} model={model} "
        f"mcp_servers={len(session.mcp_servers)}",
        file=sys.stderr,
        flush=True,
    )
    return await VeritasHarness(session).run()


if __name__ == "__main__":
    taskbridge.run(solve)
