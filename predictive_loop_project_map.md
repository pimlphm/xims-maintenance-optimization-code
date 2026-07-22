# Predictive Loop Project Map

## Project Shape
- Code directory contains one original research notebook: `Optimized_maintenance_2002_fullrun_latest.ipynb`.
- The new predictive-loop files added in this task wrap, audit, and document the notebook without rewriting its research logic.
- Notebook scale: 309 cells, 165 code cells, 144 markdown cells.

## Main Executable Files
- `Optimized_maintenance_2002_fullrun_latest.ipynb`: original unified research notebook containing HI backbone, environments, agents, baselines, governance logic, ablations, and plotting.
- `run_reproduce_current.py`: smoke-level reproducibility entry point that records environment state, scans dependencies, and generates blocker-aware outputs.
- `run_predictive_loop_smoke.py`: thin smoke wrapper around the reproducibility entry point.
- `run_predictive_loop_full.py`: full wrapper that keeps the same reporting contract but requests the full mode.
- `evaluate_predictive_loop.py`: static-analysis and artifact generation script for project mapping, leakage audit, benchmark tables, and paper-facing summaries.
- `tests/test_predictive_loop_contracts.py`: contract tests for the new predictive-loop scaffolding.

## Main Data Dependencies
- Case 1: `utility/logger.py` (code, present at historical path; search result: <TEP_CASE_DIR>/logger.cpython-311.pyc)
- Case 1: `utility/modelConfig.json` (config, present at historical path; search result: <TEP_CASE_DIR>/modelConfig.json)
- Case 1: `model/componentModel.py` (code, present at historical path; search result: <TEP_CASE_DIR>/componentModel.cpython-311.pyc)
- Case 1: `model/tepSystemModel.py` (code, present at historical path; search result: <TEP_CASE_DIR>/tepSystemModel.cpython-311.pyc)
- Case 1: `model/vaeBase.py` (code, present at historical path; search result: <TEP_CASE_DIR>/vaeBase.cpython-311.pyc)
- Case 1: `preProcessingDataTEP.py` (code, present at historical path; search result: <TEP_CASE_DIR>/preProcessingDataTEP.cpython-311.pyc)
- Case 1: `teps.h5` (data, present at historical path; search result: <TEP_CASE_DIR>/teps.h5)
- Case 1: `bestModel_200epoch/.../encoderWts.h5` (weights, present at historical path; search result: <TEP_CASE_DIR>/decoderWts_10.h5)
- Case 2: `flight_data.pkl` (data, present at historical path; search result: <DATA_ROOT>/flight_data-010.pkl)
- Case 2: `flight_header.csv` (data, present at historical path; search result: no nearby match under <DATA_ROOT>
- Case 2: `hi_repo_env234_group.pkl` (data, present at historical path; search result: <DATA_ROOT>/hi_repo_env234_group-002.pkl)
- Case 2: `process_model_best_group.weights.h5` (weights, present at historical path; search result: no nearby match under <DATA_ROOT>
- Case 2: `process_ngfaid_data.py` (code, missing at historical path; search result: no nearby match under <DATA_ROOT>
- Case 2: `marl_enhancements.py` (code, missing at historical path; search result: no nearby match under <DATA_ROOT>
- Case 2: `paper_plotting_fixes.py` (code, missing at historical path; search result: no nearby match under <DATA_ROOT>
- Case 2: `train_pairs_sample_split_window_250_step_100.pkl` (data, present at historical path; search result: no nearby match under <DATA_ROOT>

## Main Functions and Classes
- High-value classes discovered: AgentQNetwork, AttentionMaskedConv1D, AuditRecord, CTDEPolicy, CaseType, ConfigurableDQNAgent, DQNAgent, DataLoader, Dataset, DuelingDQN, DynamicScenarioEnv, EpochProgressCallback, ExperimentConfig, ExperimentLogger, FeasibilityResult, GlobalState, GovernanceConditionedAgent, GovernanceMode, GovernanceNormalized, GovernanceRaw ...
- High-value functions discovered: UniversalEnvFactory, __getattr__, __getitem__, __init__, __len__, _ablation_plot, _action_event_count, _action_from_text, _action_label_from_code, _aggregate_case2_combo, _append_framework_row, _apply_axis_style, _apply_maintenance_effect, _apply_monotonic_constraint, _axis_bounds, _beta_by_step, _block4_compile_signature, _block4_gc, _block4_keyword_governance_fallback, _bootstrap_check, _bootstrap_confidence_interval, _build_candidate_actions, _build_episode_rows_from_rollout, _build_governance_from_intent, _build_multi_env ...
- Case 1 environment stack centers on `PlantMaintenanceEnvV4`, `PlantMaintenanceEnvV3`, `MultiPlantMaintenanceEnvCTDE`, `GlobalState`, and CTDE wrappers.
- Case 2 environment stack centers on `PlantMaintenanceEnvV3`, `MultiProfileFleetEnv`, `MAPPOPolicy`, `IQLPolicy`, `CTDEPolicy`, and data split helpers.
- Governance and audit stack centers on `GovernanceRaw`, `GovernanceValidated`, `GovernanceNormalized`, `FeasibilityResult`, `LedgerStep`, and `AuditRecord`.
- Agent stack centers on `DQNAgent`, `DuelingDQN`, `LedgerAlignedDuelingDQN`, `GovernanceConditionedAgent`, `QMIXMixer`, `VDNMixer`, and actor-critic baselines.

## Existing Result Files
- No standalone result files were present in the original code directory; results are embedded inside the notebook outputs and historical saved-path strings.
- Embedded historical outputs include Case 1 and Case 2 rollout tables, dynamic governance summaries, proxy ablation tables, and many saved figure paths under the original author's desktop.

## Existing Figures
- Cell 33: `block32_case1_rollout_main_pil.png` (real rollout (historical notebook output)) from heading `Figure Cell Call: Case 1 Rollout Main Figure`.
- Cell 37: `block32_case2_rollout_main_pil.png` (real rollout (historical notebook output)) from heading `Figure Cell Call: Case 2 Rollout Main Figure`.
- Cell 41: `block32_case2_ledger_gross_profit_main_pil.png` (real rollout (historical notebook output)) from heading `Figure Cell Call: Case 2 Ledger Main Figure (gross_profit)`.
- Cell 45: `block32_case2_ledger_pm_cost_main_pil.png` (real rollout (historical notebook output)) from heading `Figure Cell Call: Case 2 Ledger Main Figure (pm_cost)`.
- Cell 49: `block32_case2_ledger_fail_cost_main_pil.png` (real rollout (historical notebook output)) from heading `Figure Cell Call: Case 2 Ledger Main Figure (fail_cost)`.
- Cell 53: `block32_case2_ledger_net_reward_journal_main_pil.png` (real rollout (historical notebook output)) from heading `Figure Cell Call: Case 2 Ledger Main Figure (net_reward_journal)`.
- Cell 59: `block32_case1_hi_ledger_composite_multi_axis.png` (real rollout (historical notebook output)) from heading `Figure Cell Call: Case 1 HI-Ledger Composite Figure`.
- Cell 63: `block32_case2_hi_ledger_composite_multi_axis.png` (real rollout (historical notebook output)) from heading `Figure Cell Call: Case 2 HI-Ledger Composite Figure`.
- Cell 66: `case2_hi_ledger_relationship_demo.png` (illustrative demo) from heading `Block 3.3a: Example HI-to-Ledger Relationship for Case 2`.
- Cell 76: `baseline_case1_main.png` (real rollout (historical notebook output)) from heading `Figure Cell Call: Case 1 Baseline Main Figure`.
- Cell 80: `baseline_case2_main.png` (real rollout (historical notebook output)) from heading `Figure Cell Call: Case 2 Baseline Main Figure`.
- Cell 172: `framework_ablation_case1.png` (proxy) from heading `Figure Cell Call: Framework Ablation Main Figure (Case 1)`.
- Cell 176: `framework_ablation_case2.png` (proxy) from heading `Figure Cell Call: Framework Ablation Main Figure (Case 2)`.
- Cell 180: `framework_ablation_mechanism.png` (proxy) from heading `Figure Cell Call: Framework Ablation Mechanism Summary`.
- Cell 184: `fig_A_method_validation_composite_case1.png` (real rollout (historical notebook output)) from heading `Figure Cell Call: Figure A Method Validation Composite`.
- Cell 184: `fig_A_method_validation_composite_case2.png` (real rollout (historical notebook output)) from heading `Figure Cell Call: Figure A Method Validation Composite`.
- Cell 188: `fig_B_case1_coordination_dashboard.png` (real rollout (historical notebook output)) from heading `Figure Cell Call: Figure B Case 1 Coordination Dashboard`.
- Cell 192: `fig_C_case2_scalability_risk_dashboard.png` (real rollout (historical notebook output)) from heading `Figure Cell Call: Figure C Case 2 Scalability Risk Dashboard`.
- Cell 196: `fig_D_governance_comparison_matrix_case1.png` (real rollout (historical notebook output)) from heading `Figure Cell Call: Figure D Governance Comparison Matrix`.
- Cell 196: `fig_D_governance_comparison_matrix_case2.png` (real rollout (historical notebook output)) from heading `Figure Cell Call: Figure D Governance Comparison Matrix`.
- Cell 200: `governance_ledger_dotplot_case1.png` (real rollout (historical notebook output)) from heading `Figure Cell Call: Governance Ledger Dotplot`.
- Cell 200: `governance_ledger_dotplot_case2.png` (real rollout (historical notebook output)) from heading `Figure Cell Call: Governance Ledger Dotplot`.
- Cell 204: `learning_curves.png` (real rollout (historical notebook output)) from heading `Figure Cell Call: Learning Curves`.
- Cell 208: `cost_decomposition.png` (real rollout (historical notebook output)) from heading `Figure Cell Call: Cost Decomposition`.
- Cell 212: `learning_curves.png` (real rollout (historical notebook output)) from heading `Figure Cell Call: Plot Bundle Main`.

## Real vs Demo vs Proxy
- Real historical rollout evidence: Case 1 and Case 2 rollout tables (cells 25, 27, 29), baseline completeness (cell 72), and many `block32_*` / `baseline_*` saved figures.
- Proxy evidence: framework ablation tables and interpretation in cell 168 explicitly describe several baselines as measured proxies rather than exact component removals.
- Illustrative/demo evidence: `case2_hi_ledger_relationship_demo.png` and narrative example cells are explicitly illustrative, not core benchmark evidence.

## Fragile or Duplicated Blocks
- The notebook depends on run-order state across 300+ cells and contains multiple re-import/bootstrap blocks.
- Cell 7 hard-codes `<LOCAL_PATH>` paths and creates package markers on disk, which is fragile and non-portable.
- Cell 106 still exposes a stub `main()` path, so notebook execution does not naturally converge to a single reproducible command.
- Cell 166 reuses cached episode-level benchmark logs and can render plots from cached state rather than a fresh rerun.

## Possible Leakage Risks
- Case 2 explicitly loads `train_pairs_sample_split_*` artifacts, which indicates sample-level splitting and likely violates the required asset/sequence-level separation.
- Case 1 split provenance is not explicit in the notebook output, so trajectory-level separation is not yet verified.
- Several figures are generated from cached block state or embedded notebook outputs rather than freshly exported metrics files.
- Hard-coded historical paths make it easy to mix current and old artifacts without a clean provenance boundary.
- The notebook's own contract tests fail in cell 305, meaning key governance and ledger objects are not guaranteed to be in scope when evidence is generated.
