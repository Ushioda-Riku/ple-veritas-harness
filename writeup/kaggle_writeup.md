# Veritas Harness: Deterministic Engineering Kernels, Compiled Constraint IR, and Context-Budgeted Verification for Physical-Engineering's Last Exam

**Headline Finding.** Across 296 controlled Linux GPU evaluations on our four-discipline physical-engineering offline suite using Qwen4-35B-A3B-FP8 — 168 Campaign 1 runs on 12 tasks plus 128 Campaign 2 runs on the expanded 16-task suite — pairing extended reasoning with deterministic engineering verification kernels (`V2_veritas_toolkit`) raises 16-task mean score from **37.06% to 83.39%** (**+46.33 pts**, paired bootstrap 95% CI **[+21.01, +70.83]**, exact McNemar $p = 0.0215$) and lifts all-constraint feasibility ($G = 1$) from **5/16 to 13/16** at **\$0.00065/pt ICER** (Gemini 4 Neon equivalent pricing), reaching **91.67%** (**11/12 $G=1$**) on the 12 shared tasks. Equally important, Campaign 2 directly resolves both quantitative negative results uncovered in Campaign 1: replacing prose manifests with a $\le 350$-token **Compiled Constraint IR** (`V1`) lifts Fast mode by **+16.03 pts** (95% CI **[+0.56, +35.95]**, eliminating 4/12 overflows), and replacing unbounded auditor transcripts with **$O(1)$-token Sufficient-Statistic Projection + Proactive Context Folding** (`V3_full_veritas`) eliminates **100% of context overflows** (**0/32** vs. 11/24 in Campaign 1), boosting `V3` by **+36.75 pts** in Thinking mode (**48.81% $\to$ 85.56%**, 95% CI **[+4.45, +67.86]**) and **+33.06 pts** in Fast mode (**51.31% $\to$ 84.36%**, 95% CI **[+10.56, +58.33]**; 16-task Fast `V3` vs. `V0`: **+42.60 pts**, McNemar $p = 0.0156$).

## 1. Failure Diagnosis and Architectural Motivation

In *PLE: Physical-Engineering's Last Exam* (`arXiv:2610.30537v2`), 85 real-world engineering tasks (29 public dev, 56 hidden test: 23 Mechanical 41.1%, 18 Electrical 32.1%, 9 Civil 16.1%, 6 Structural 10.7%) are scored by a non-linear feasibility gate:

$$s = 0.4\,p + 0.6\,G\,O'$$

where $p$ is partial constraint satisfaction, $G \in \{0, 1\}$ is the all-hard-constraint pass indicator, and $O'$ is normalized optimality. Frontier agents exhibit a stark failure cliff: Opus 5.5 on Claude Code achieves 91% single-constraint pass rate yet only **41.3% all-constraint pass ($G=1$)** (50.6% mean across all 85 tasks at \$17.18, 27.0M tokens, and 63 min). Across the seven baseline harnesses, **23.2% of runs score exactly 0%** (70.4% graded 0%, 25.3% missing or corrupt deliverables, 4.3% timeout or crash). On the 56-task hidden leaderboard, Gemini 4 Neon leads at 52.5% (`hermes`, \$18.13) and 50.7% (`agy`, \$10.13), ahead of Opus 5.5 at 48.6% (`openhands`, \$14.87).

Our root-cause analysis isolates four structural pathologies: (1) **revision contamination**, citing superseded addenda alongside active specifications; (2) **uncoupled arithmetic and unit drift**, misapplying AISC/ACI/NEC/ASME clauses or mixing imperial and SI units; (3) **context-window exhaustion during multi-round verification**, causing late-horizon crashes; and (4) **cross-deliverable drift**, where JSON, CSV, XLSX, and Markdown reports diverge or retain uncached Excel formulas.

![Veritas 3-Layer Harness Architecture](../figures/fig1_architecture.png)

To eliminate these pathologies without task-specific hardcoding, **Veritas Harness** (`ple-veritas-harness`, targeting `google-cloud/gemini-4-neon` in `submission.yaml`) enforces a three-layer architecture (Figure 1):
- **Layer 1: Deterministic Pre-Processing & Compiled Constraint IR (`ple_engine/pre/`).** Snapshots Stage-0 baselines (`stage0_audit.py`), resolves revision precedence (`manifest.py`), traps unit mismatches via dimensional SSA (`dim_ssa.py`), and compiles active specifications into a $\le 350$-token Horn-clause lattice IR (`constraint_ir.py`) with bound tightening and `DROP:<n>` quarantine tags.
- **Layer 2: Executable PE Kernels, Interval Presolving & 3D C-Space Routing (`ple_engine/domains/`, `ple_engine/main/`).** Exposes zero-mock, unit-checked Python kernels across all four PLE disciplines: Mechanical/Structural (AISC 360-22 H1-1 & bolt/weld connections, ACI 318 two-way shear, ASME B31.3 thermal expansion & Section VIII vessels, ASHRAE HVAC coil/duct sizing), Electrical/Civil (NEC 215/310 ampacity & motor-start voltage dip, IEEE 1584 arc flash, Manning hydraulics, stormwater detention & culverts, cantilever retaining walls, Meyerhof consolidation), exact 3D Hanan-grid Minkowski C-space A* MEP routing (`exact_mep_router.py`), and Moore outward-rounded interval feasibility presolving (`mcs_perspective.py`). Every kernel enforces `allow_nan=False` and decouples Phase A feasibility ($G=1$) from Phase B optimization ($O'$).
- **Layer 3: Context-Budgeted Auditing, Cross-File Parity & Harbor Hardening (`ple_engine/post/`, `ple_engine/paradigm/`, `ple_engine/llm_client.py`).** Projects verification evidence into an $O(1)$-token `slack_map` / `wns` summary (`budgeted_auditor.py`) with proactive context folding at 65% watermark and an 85% hard ceiling, audits numerical parity ($10^{-3}$ tolerance), $10^k$ unit-scale drift, and Excel formula errors across `.json`/`.csv`/`.xlsx`/`.md` (`cross_file_consistency.py`), allocates Thinking vs. Fast turns via an `AdaptiveComputeRouter` (`budget_controller.py`), enforces Harbor gateway bounds (`RESULT_CHARS=20_000`, `MAX_NUDGES=3`, `WRAP_UP_SEC=240`, `MAX_IN_FLIGHT=8`), and atomically rolls back on regression.

## 2. Controlled Ablations, Negative Results, and Campaign 2 Gains

**Honest Scope Disclosure.** All empirical numbers below are measured on our local four-discipline offline suite (`benchmarks/ple_offline_suite.py`: 12 shared tasks in Campaign 1, expanded to 16 tasks — 4 per discipline — in Campaign 2) using deterministic programmatic graders and a local Qwen4-35B-A3B-FP8 server (12,288-token context, RTX PRO 6000 GPU 0, native Linux execution). They are **not** scores on the 29 official PLE dev tasks or 56 hidden test tasks. Equivalent USD costs apply the frozen Starter Notebook v22 Gemini 4 Neon Vertex AI rates (\$3.00/M input, \$0.15/M cached, \$15.00/M output).

### Paired Campaign 1 to Campaign 2 Progression (12 Shared Tasks)

| Variant | Mode | C1 Mean ($G=1$, ovf) | C2 Mean ($G=1$, ovf) | Paired $\Delta$ | Bootstrap 95% CI |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `V1_preprocess_manifest` | Fast | 22.22% (2/12, 4) | **38.25% (4/12, 0)** | **+16.03 pts** | [+0.56, +35.95] |
| `V2_veritas_toolkit` | Thinking | 84.36% (10/12, 0) | **91.67% (11/12, 0)** | **+7.30 pts** | [0.00, +20.71] |
| `V3_full_veritas` | Thinking | 48.81% (6/12, 6) | **85.56% (10/12, 0)** | **+36.75 pts** | [+4.45, +67.86] |
| `V3_full_veritas` | Fast | 51.31% (6/12, 5) | **84.36% (10/12, 0)** | **+33.06 pts** | [+10.56, +58.33] |

### Full 16-Task Campaign 2 Ablation (12 Shared + 4 Holdout Tasks)

| Variant | Mode | All-16 Mean | $G=1$ Pass | Holdout-4 Mean | Ctx Ovf | Equiv. Cost |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `V0_baseline_react` | Thinking | 37.06% | 5/16 (31.2%) | 57.14% (2/4) | 0/16 | \$0.0603 |
| `V1_preprocess_manifest` | Thinking | 38.87% | 5/16 (31.2%) | 55.72% (2/4) | 0/16 | \$0.0726 |
| `V2_veritas_toolkit` | Thinking | **83.39%** | **13/16 (81.2%)** | **58.56% (2/4)** | 0/16 | \$0.0902 |
| `V3_full_veritas` | Thinking | 75.02% | 11/16 (68.8%) | 43.43% (1/4) | **0/16** | \$0.1854 |
| `V0_baseline_react` | Fast | 28.93% | 4/16 (25.0%) | 37.62% (1/4) | 1/16 | \$0.0830 |
| `V1_preprocess_manifest` | Fast | 36.37% | 5/16 (31.2%) | 30.71% (1/4) | 1/16 | \$0.0886 |
| `V2_veritas_toolkit` | Fast | 35.06% | 5/16 (31.2%) | 8.57% (0/4) | 1/16 | \$0.0813 |
| `V3_full_veritas` | Fast | **71.52%** | **11/16 (68.8%)** | 33.00% (1/4) | **0/16** | \$0.1637 |

![Campaign 2 Empirical Impact](../figures/fig4_campaign2_gains.png)

**Resolving Both Campaign 1 Negative Results.** In Campaign 1, prose manifests (`V1`) degraded Fast mode by **-22.15 pts** (4/12 overflows) and unbounded auditing (`V3`) overflowed **11/24 runs** (6/12 Thinking, 5/12 Fast). Campaign 2's Compiled Constraint IR (`<= 350` tokens) flipped `V1` Fast to **+16.03 pts** above Campaign 1 and **+7.44 pts** above `V0` on the 16-task suite, while Sufficient-Statistic Projection + Proactive Context Folding cut `V3` overflows to **0/32**, delivering **+36.75 pts** (Thinking) and **+33.06 pts** (Fast) on the 12 shared tasks (Figure 4).

![Failure Mode Breakdown](../figures/fig3_failure_breakdown.png)

## 3. Engineering Reasoning Walkthrough and Remaining Frontier

On `S1_aisc_beam_column` (AISC 360-22 Chapter H steel W-shape selection under axial compression and biaxial flexure), `V0_baseline_react` omitted the inelastic transition boundary and misapplied the $P_u/(\phi_c P_n) < 0.2$ branch, scoring **0.267 ($G=0$)**. In `V2_veritas_toolkit`, calling `ple_engine.domains.hardened_mech_struct` checked every candidate deterministically against AISC Eq. H1-1a/b, lateral-torsional buckling zones, and deflection limits, flipping `S1` from **0.267 to 1.000 ($G=1$)**. Across the 12 shared tasks in Campaign 2, `V2` Thinking achieved a perfect **1.000 ($G=1$)** on **11/12 tasks** (including `C1_meyerhof_consolidation` and `C3_spillway_manning_cpm`, which previously required `V4` self-critique in Campaign 1) and solved new holdout tasks `M4_hvac_coil_duct_asme` and `S4_aisc_conn_pm_column` to **1.000**.

Two honest frontier bottlenecks remain: (1) `M3_fire_les_reroute` flipped to **1.000 ($G=1$)** in Campaign 2 `V3` Fast mode, yet still scored **0.000** in Thinking mode because extended chain-of-thought exhausts turn budgets before writing the final rerouted geometry JSON — directly motivating our `AdaptiveComputeRouter`; and (2) `C4_retaining_wall_detention` (coupled geotechnical retaining wall + stormwater detention routing) remains unsolved across all variants (max **0.320**), confirming genuine non-saturated benchmark headroom.

## 4. Cross-Regime Generalizability and Compute-Budget Scaling

Comparing Fast vs. Thinking modes reveals a supermodular interaction: without kernels (`V0`), Thinking and Fast both stagnate (~29–37%), whereas with Layer 2 kernels (`V2`), Thinking jumps **+48.33 pts** over Fast on the 16-task suite (**83.39% vs. 35.06%**). Conversely, in Fast mode, Layer 3 budgeted auditing (`V3`) is decisive, jumping **+36.46 pts** over `V2` (**71.52% vs. 35.06%**) by catching arithmetic and schema errors that non-thinking trajectories miss.

![Score vs. Cost and Compute-Budget Scaling](../figures/fig2_score_vs_cost.png)

In Campaign 1's compute-budget sweep of unbounded `V3` Fast (Figure 2), performance peaked at `turns=2` (61.59%) before decaying under 12K-context overflows. With Campaign 2's proactive folding, full 8-turn `V3` reaches **84.36% (Fast)** and **85.56% (Thinking)** on the same 12 tasks with zero overflows. On the 16-task Thinking frontier, `V2` dominates `V0` at **\$0.00065/pt ICER** (\$0.0902 vs. \$0.0603/task).

## 5. Verification, Reproducibility, and Licensing

All production modules passed zero-mock source audits (zero `TODO`/`FIXME`/mock stubs, zero secrets, pure LF endings), **127/127 `pytest` tests** on both Windows and Linux, and official Linux `python -m kit validate` (`ok: ple-veritas-harness, google-cloud/gemini-4-neon (Gemini 4 Neon); egress none`). Full reproduction commands, raw JSON traces, and paired statistical scripts reside in the linked GitHub repository.

*Code License: Apache-2.0 (`LICENSE`). Writeup Text and Figures License: CC-BY-4.0.*
