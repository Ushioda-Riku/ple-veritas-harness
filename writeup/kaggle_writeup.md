# Veritas Harness: Deterministic Kernels, Compiled Constraint IR, and Context-Budgeted Auditing for Physical-Engineering's Last Exam

Physical-engineering benchmarks enforce an all-or-nothing feasibility gate where a single violated constraint collapses the entire design score. Across 296 controlled Linux GPU evaluations on a four-discipline offline engineering suite using Qwen4-35B-A3B-FP8, pairing extended reasoning with deterministic engineering verification kernels lifts 16-task mean score from 37.06% to 83.39% and all-constraint pass rate from 5/16 to 13/16 at an incremental cost of USD 0.00065 per point. In Campaign 2, replacing prose manifests with a compiled constraint intermediate representation and projecting audit traces into fixed-size sufficient statistics eliminates 100% of context-window overflows and raises full-pipeline auditing by +36.75 points in Thinking mode and +33.06 points in Fast mode. Campaign 3 adds eight Stage-2 readiness modules covering Z-Buffer Scope Occlusion (ZBSO), streaming CAD/BIM/PDF inspection, HC4Revise interval contraction with nonlinear IIS and MaxFS, immutable SSA design ledgers with WNS/TNS sensitivity, a V1 decision-speed commit gate, Gemini 4 Neon EOQ/CliffCompaction with MemTrace SHA-256 validation, exact rounding-interval LVS parity with SQLite WAL MCP pinning, and Chow-Robbins VoI audit stopping.

## 1. Premise and Failure Structure

In Physical-Engineering's Last Exam (arXiv:2610.30537v2), 85 tasks span 29 public development and 56 hidden test problems across four disciplines: Mechanical 41.1%, Electrical 32.1%, Civil 16.1%, and Structural 10.7%. Every submission is graded under a non-linear feasibility gate:

`score = 0.4 * p + 0.6 * G * O_prime`

Here `p` denotes partial constraint satisfaction, `G` in `{0, 1}` is the binary indicator that every hard constraint passes, and `O_prime` is normalized optimality. Under this metric, a 91% per-constraint pass rate still collapses to `G = 0` on most tasks. On the official benchmark, Opus 5.5 on Claude Code reaches only 41.3% `G = 1` and 50.6% mean score at USD 17.18 and 63 minutes per task, while 23.2% of runs across seven baseline harnesses score 0% due to graded failure (70.4%), missing or corrupt deliverables (25.3%), and timeouts or crashes (4.3%). On the 56-task hidden split, Gemini 4 Neon leads at 52.5% on Hermes (USD 18.13) and 50.7% on Agy (USD 10.13).

Inspecting baseline trajectories isolates four mechanical causes of `G = 0`:

1. **Revision contamination.** Agents read superseded drawings or addenda alongside governing revisions and enforce obsolete bounds.
2. **Uncoupled arithmetic and unit drift.** Free-form scripts misapply AISC, ACI, NEC, or ASME clauses or mix imperial and SI units silently.
3. **Context exhaustion during verification.** Multi-round audit transcripts overflow fixed context ceilings before final deliverables are written.
4. **Cross-deliverable divergence.** JSON, CSV, XLSX, CAD, and Markdown outputs report conflicting values or leave uncached Excel formulas.

## 2. Architecture

Veritas Harness targets `google-cloud/gemini-4-neon` in `submission.yaml` with zero task-specific hardcoding. Its three layers map one-to-one onto the four failure modes above.

![Veritas 3-Layer Harness Architecture](../figures/fig1_architecture.png)

- **Layer 1: Deterministic Pre-Processing, ZBSO Lattice, and Compiled Constraint IR.** `ple_engine/pre/` snapshots Stage-0 baselines, resolves document revision precedence via a Z-Buffer Scope Occlusion partial-order lattice (`zbso_lattice.py`, Tarjan SCC cycle quarantine, `OPAQUE_FULL`/`OPAQUE_DELTA`/`TRANSLUCENT` occlusion), extracts architectural feet-inches, dimensional units, multi-row header trees, DXF glyphs, and streaming IFC byte-offset indices (`cad_bim_extractor.py`), and compiles active requirements into a 350-token Horn-clause constraint IR with tightened bounds and `DROP` quarantine tags.
- **Layer 2: Executable Kernels, Hard-Gate Optimization, SSA Ledger, and V1 Commit Gate.** `ple_engine/domains/` and `ple_engine/main/` expose unit-checked Python kernels across all four disciplines: AISC 360-22 interaction and connections, ACI 318 two-way shear, ASME B31.3 thermal expansion and Section VIII vessels, ASHRAE HVAC coil and duct sizing, NEC 215/310 ampacity and motor-start voltage dip, IEEE 1584 arc flash, Manning hydraulics, stormwater detention, cantilever retaining walls, and Meyerhof consolidation. Spatial routing uses an exact 3D Hanan-grid Minkowski C-space A* router. Campaign 3 adds `hard_gate_optimizer.py` (HC4Revise interval contraction, elastic-filtered nonlinear IIS diagnosis, reweighted-L1 MaxFS fallback, and Phase-II exact L1 penalty optimization), `ssa_design_ledger.py` (immutable `var@vN` dependency DAG with transitive `STALE` invalidation and scale-aware VLSI WNS/TNS finite-difference sensitivity), and `v1_commit_gate.py` (unidirectional `EXPLORE -> V1_COMMIT -> FINAL_APPROACH` state machine with lexicographic Best-Verified-Incumbent atomic snapshots).
- **Layer 3: Cache-Aware Context Control, LVS Parity, MCP Pinning, and VoI Auditing.** `ple_engine/llm_client.py` and `ple_engine/artifact_ledger.py` implement model-aware `COMPACT_AT_TOKENS: auto` (320K for Gemini 4 Neon), EOQ optimal epoch sizing, 4.5-minute idle-pause opportunistic compaction, CliffCompaction (rebuilt from canonical turns so compactions are never re-compacted), and MemTrace SHA-256 `STALE_EVIDENCE` validation. `ple_engine/post/preflight_lvs_mcp.py` performs exact `Fraction`/`Decimal` rounding-interval parity with `KNOWN_SCALE_TRAPS`, streaming DXF `DIMENSION` override, IFC dangling-reference/unit-assignment, and PDF `FlateDecode` integrity checks, plus a SQLite WAL `MCPLedger` with RAW SHA-256 artifact pinning and a `MonotonicParetoArbitrator` that enforces Phase-Split protection on irreversible MCP side effects. `ple_engine/post/voi_stopping.py` gates audit rounds via an online Beta-Binomial Chow-Robbins Value-of-Information stopping rule and a fail-safe high `ReasoningEffortScheduler` ratchet.

## 3. Experimental Setup and Scope

All empirical measurements come from our local four-discipline offline suite in `benchmarks/ple_offline_suite.py` using deterministic programmatic graders on a local Qwen4-35B-A3B-FP8 vLLM server with a 12,288-token context window on RTX PRO 6000 GPU under native Linux. Campaign 1 evaluated 12 tasks across five variants and a turn-scaling sweep, totaling 168 runs. Campaign 2 expanded the suite to 16 tasks with 4 tasks per discipline and executed 128 paired runs across four variants in both Thinking and Fast modes. These are local offline measurements, not official scores on the 29 public development or 56 hidden test tasks. Equivalent USD cost uses frozen Gemini 4 Neon Vertex AI rates: USD 3.00 per million input tokens, USD 0.15 cached, and USD 15.00 output.

## 4. Empirical Progression from Campaign 1 to Campaign 3

Campaign 1 established that deterministic kernels dominate free-form reasoning in Thinking mode, lifting `V2` from 37.14% to 84.36% on the 12-task suite, while exposing two failure modes: prose manifests in `V1` degraded Fast mode by -22.15 points with 4 context overflows, and unbounded multi-round auditing in `V3` overflowed 6 of 12 Thinking runs and 5 of 12 Fast runs.

Campaign 2 replaced prose manifests with the 350-token Compiled Constraint IR and replaced raw audit transcripts with constant-size sufficient-statistic projection plus proactive folding. Table 1 reports paired before-and-after results on the 12 shared tasks.

| Variant | Mode | C1 Mean | C1 G=1 | C1 Ovf | C2 Mean | C2 G=1 | C2 Ovf | Paired Delta | 95% CI |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `V1` | Fast | 22.22% | 2/12 | 4 | **38.25%** | 4/12 | 0 | **+16.03** | +0.56 to +35.95 |
| `V2` | Thinking | 84.36% | 10/12 | 0 | **91.67%** | 11/12 | 0 | **+7.30** | 0.00 to +20.71 |
| `V3` | Thinking | 48.81% | 6/12 | 6 | **85.56%** | 10/12 | 0 | **+36.75** | +4.45 to +67.86 |
| `V3` | Fast | 51.31% | 6/12 | 5 | **84.36%** | 10/12 | 0 | **+33.06** | +10.56 to +58.33 |

Table 2 reports the complete Campaign 2 ablation across all 16 tasks, separating the 4 new zero-leakage holdout tasks.

| Variant | Mode | All-16 Mean | G=1 | Holdout-4 | Ovf | Cost (USD) | Delta vs V0 | McNemar p |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `V0` | Thinking | 37.06% | 5/16 | 57.14% | 0 | 0.0603 | baseline | -- |
| `V1` | Thinking | 38.87% | 5/16 | 55.72% | 0 | 0.0726 | +1.81 | 1.000 |
| `V2` | Thinking | **83.39%** | **13/16** | **58.56%** | 0 | 0.0902 | **+46.33** | **0.021** |
| `V3` | Thinking | 75.02% | 11/16 | 43.43% | 0 | 0.1854 | +37.97 | 0.070 |
| `V0` | Fast | 28.93% | 4/16 | 37.62% | 1 | 0.0830 | baseline | -- |
| `V1` | Fast | 36.37% | 5/16 | 30.71% | 1 | 0.0886 | +7.44 | 1.000 |
| `V2` | Fast | 35.06% | 5/16 | 8.57% | 1 | 0.0813 | +6.13 | 1.000 |
| `V3` | Fast | **71.52%** | **11/16** | 33.00% | 0 | 0.1637 | **+42.60** | **0.016** |

![Campaign 2 Empirical Impact](../figures/fig4_campaign2_gains.png)

Three findings govern system design. First, removing context bloat reverses both Campaign 1 regressions: `V3` overflows fall from 11/24 to 0/32, and `V1` Fast shifts from -22.15 points below baseline to +7.44 points above baseline. Second, reasoning depth and deterministic kernels are supermodular: without kernels, Thinking and Fast both stall near 29% to 37%; with kernels in `V2`, Thinking exceeds Fast by +48.33 points. Third, in Fast mode without extended chain-of-thought, Layer 3 budgeted auditing in `V3` supplies the missing verification loop, adding +36.46 points over `V2`.

![Failure Mode Breakdown](../figures/fig3_failure_breakdown.png)

## 5. Mechanism, Compute Scaling, and Remaining Bottlenecks

On `S1_aisc_beam_column`, `V0` omitted the inelastic buckling transition and misapplied the low-axial branch of AISC Eq. H1-1, scoring 0.267 with `G = 0`. Calling `ple_engine.domains.hardened_mech_struct` in `V2` evaluated every candidate section against exact AISC H1-1a/b, lateral-torsional buckling, and deflection bounds, flipping `S1` to 1.000 with `G = 1`. The same mechanism drove 11 of 12 shared tasks and new holdout tasks `M4` and `S4` to 1.000 in `V2` Thinking.

![Score vs. Cost and Compute-Budget Scaling](../figures/fig2_score_vs_cost.png)

In Campaign 1's turn-scaling sweep of unbounded `V3` Fast, accuracy peaked at 2 turns at 61.59% before collapsing under 12K-token overflows. With Campaign 2's proactive folding, full 8-turn `V3` sustains 84.36% in Fast mode and 85.56% in Thinking mode with zero overflows. Campaign 3 addresses the two remaining bottlenecks directly: `v1_commit_gate.py` prevents turn-budget exhaustion before final JSON/deliverable emission (fixing the `M3_fire_les_reroute` failure mode), while `hard_gate_optimizer.py` and `ssa_design_ledger.py` handle coupled multi-constraint holdouts like `C4_retaining_wall_detention`.

## 6. Verification and Licensing

All production modules passed manual visual and static audits with zero mocks, zero stubs, zero placeholders, zero secrets, and pure LF line endings. Automated verification passed 146/146 `pytest` tests covering Campaigns 1, 2, and 3, alongside official Linux `python -m kit validate` confirming `ple-veritas-harness`, `google-cloud/gemini-4-neon`, and `egress none`. Code is licensed under Apache-2.0; writeup prose and figures are licensed under CC-BY-4.0.
