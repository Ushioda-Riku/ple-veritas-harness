# ple-harness

Autonomous agent harness for Physical-Engineering's Last Exam targeting multi-format project corpora across structural, civil, electrical, and mechanical engineering. Designed for isolated execution within the PLE competition container limits of 2 CPUs, 4 GB RAM, read-only `/opt/harness`, and a 6-hour per-task budget over WebSocket JSON frames.

## Architecture: 3-Layer Veritas Harness

1. **Pre-Processing Layer.** Indexes `workdir`, resolves document revision precedence to quarantine superseded specifications, snapshots Stage-0 baselines, traps cross-corpus unit/dimensional conflicts via dimensional SSA, and extracts a source-traced requirement register binding code clauses, units, and limits to native files.
2. **Main Execution Layer.** Drives tool-augmented solving over shell, MCP applications, and deterministic Python engineering kernels (Mechanical/Structural, Electrical/Civil, 3D MEP corner-trim & shallow-overlap geometry, MARCO-Lite MCS repair plans, perspective cuts, and trust-region NLP polish) enforcing Phase A feasibility ($G = 1$) before Phase B cost minimization.
3. **Post-Processing and Gate Layer.** Executes deterministic Stage-0 cached-formula and CAD/BIM audits, AST claim re-derivation, multi-corner STA with selective 3-channel TMR sign-off, a context-isolated independent auditor, and a Surgical CEGAR atomic rollback gate prior to deadline delivery.

## Competition Configuration

`submission.yaml` declares the build step, WebSocket entrypoint `serve.py`, and target Stage 2 model:

```yaml
name: ple-veritas-harness
model_api: google-cloud/gemini-4-neon
```

No API keys are stored in the repository. Runtime inference reads `MODEL_BASE_URL`, `MODEL_API_KEY`, and `HTTPS_PROXY` injected by the competition evaluator.

## Reproducibility

```bash
uv run python -m pytest -q tests/
python -m kit validate
uv run python benchmarks/run_ablation_eval.py --base-url <ENDPOINT> --model <MODEL> --out benchmarks/results.json
uv run python benchmarks/adapt_results.py --input benchmarks/results.json --output benchmarks/adapted.json
uv run python benchmarks/generate_figures.py --fast benchmarks/adapted_fast.json --thinking benchmarks/adapted_thinking.json --scaling benchmarks/scaling.json --outdir figures/
```

## Directory Layout

```text
ple-harness/
├── submission.yaml                  # Competition entry manifest
├── serve.py                         # WebSocket harness server
├── harness.py                       # VeritasHarness main loop
├── taskbridge.py                    # Harbor WebSocket JSON-RPC bridge
├── ple_engine/
│   ├── pre/                         # Corpus manifest, Stage-0 audit, table headers, dim SSA, pipeline
│   ├── main/                        # BVH/MEP geometry, reroute advisor, MCS/perspective optimizer, CAD export
│   ├── domains/                     # Verified Mechanical, Structural, Electrical, Civil kernels & dispatchers
│   ├── paradigm/                    # Multi-corner STA-TMR & Surgical CEGAR rollback gate
│   ├── post/                        # Clean-room claim/trace audit & statistical analyzer
│   ├── protocol_guards.py           # Harbor concurrency gate, strict JSON, 15s reserve, re-verify
│   └── harness_hooks.py             # Lifecycle hook coordinator & 150K 4-block checkpointing
├── benchmarks/
│   ├── ple_offline_suite.py         # 12-task 4-discipline physical-engineering suite
│   ├── run_ablation_eval.py         # Multi-variant LLM ablation runner
│   ├── adapt_results.py             # Raw JSON -> figure schema & PLE-56 reweighter
│   └── generate_figures.py          # 300-DPI clinical figure generator
├── tests/                           # Zero-mock unit, integration, and loopback Harbor E2E tests
├── figures/                         # Generated 300-DPI PNG figures
├── writeup/                         # Stage 1 Kaggle writeup (CC-BY-4.0)
└── LICENSE                          # Apache-2.0 license text
```

## Licensing

All source code in this repository is licensed under Apache-2.0. The Stage 1 writeup and figures under `writeup/` and `figures/` are licensed under CC-BY-4.0.
