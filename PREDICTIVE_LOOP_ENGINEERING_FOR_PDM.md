# Predictive Loop Engineering for Predictive Maintenance

## Closed-Loop Flow
```mermaid
flowchart TD
    A[Observation and Context] --> B[Health Prediction Loop]
    B --> C[Action Feasibility Loop]
    C --> D[Governance Loop]
    D --> E[RL Decision Loop]
    E --> F[Environment Feedback Loop]
    F --> G[Evaluation Loop]
    G --> H{Targets Met?}
    H -- Yes --> I[Archive Evidence and Stop]
    H -- No --> J[Agent Repair Loop]
    J --> B
```

## Loop Table

| Loop | Inputs | Process | Outputs | Failure Mode | Verification |
| --- | --- | --- | --- | --- | --- |
| Health Prediction | raw observations, frozen HI backbone, historical degradations | extract HI/RUL, estimate trend, identify trigger regions | HI, RUL, trigger flags, uncertainty notes | missing pretrained weights or data drift | check HI/RUL ranges and backbone availability |
| Action Feasibility | HI, cooldowns, spares, crew, budget, thresholds | compute valid action set and reasons | valid action mask, mask reasons | invalid set empty or out of range | assert masks align with action space and reasons are populated |
| Governance | natural language intent, profiles, safety rules | validate schema, clip ranges, normalize, vectorize | governance config, rule status, governance vector | unsupported fields or unsafe weights | clip-range tests and config hash logging |
| RL Decision | observation, governance vector, valid action mask | produce head-wise Q values, aggregate, apply mask, choose action | chosen action, Q explanations | action chosen outside valid set | masked argmax and violation-rate checks |
| Environment Feedback | action, env state, process model | apply maintenance effect, update resources, compute ledger | next state, downtime, ledger decomposition | ledger keys missing or non-finite | ledger reconstruction checks and info contract tests |
| Evaluation | rollout records, figures, metrics, seeds | aggregate results, compare baselines, render plots, map evidence to claims | tables, plots, audit vignettes, claim map | cached figures or hard-coded numbers | require source CSV/JSON references for every figure |
| Agent Repair | failed metrics, blocker reports, failed tests | diagnose, patch minimally, rerun only impacted loops | improved artifacts, updated blocker state | patch changes research logic silently | diff review, smoke rerun, explicit change log |

## Code Mapping
- Health Prediction Loop: `SystemModel`, `VAEConvInterpretable`, `HiSystemAndRul`, `PreProcessData`, `_compute_rul`, `_extract_hi_sequence`.
- Action Feasibility Loop: `PlantMaintenanceEnvV3`, `PlantMaintenanceEnvV4`, `MultiPlantMaintenanceEnvCTDE`, `FeasibilityResult`, `_compute_feasibility_reasons`, `_get_valid_actions_at_step`.
- Governance Loop: `GovernanceRaw`, `GovernanceValidated`, `GovernanceNormalized`, `GovernanceMode`, `_build_governance_from_intent`, `_coerce_governance_config`, `_safe_governance_compile`.
- RL Decision Loop: `DQNAgent`, `DuelingDQN`, `LedgerAlignedDuelingDQN`, `GovernanceConditionedAgent`, `QMIXMixer`, `VDNMixer`, `_mask_logits_numpy`, `_policy_value`.
- Environment Feedback Loop: `PlantMaintenanceEnvV3.step`, `PlantMaintenanceEnvV4.step`, `MultiProfileFleetEnv`, `_apply_maintenance_effect`, `LedgerStep`.
- Evaluation Loop: `_eval_case1_agent`, `_eval_case2_policy`, `_compute_trajectory_level_metrics`, plot cells 31-300, `output_plot_coverage`.
- Agent Repair Loop: `run_reproduce_current.py`, `evaluate_predictive_loop.py`, `tests/test_predictive_loop_contracts.py`, `BLOCKER_REPORT.md`.

## Claim to Executable Evidence
- Claim: Frozen HI backbone is the single source of health truth.
  Evidence: notebook cells 11-13, project map, leakage audit, and future smoke metrics once external dependencies are restored.
- Claim: Governance is compiled, clipped, and auditable before action selection.
  Evidence: governance classes in cell 6, governance loop mapping, and contract tests for weight clipping.
- Claim: Feasibility shielding prevents invalid actions.
  Evidence: feasibility classes/functions plus contract tests and future valid-action trace exports.
- Claim: Ledger-aligned decomposition explains scalar reward.
  Evidence: ledger helpers, cell 152 audit vignette, and reconstruction checks in the test suite.
- Claim: Cross-case methodology is unified.
  Evidence: universal environment factory in cell 160, cross-case sections in the notebook, and figure manifest classification.

## Stop Condition
- Backup exists and is documented.
- Static project map, data index, leakage audit, and predictive-loop design doc exist.
- Smoke reproducibility command either runs both cases or writes a precise blocker report.
- Benchmark tables, figure manifest, and claim-evidence matrix are generated with honest provenance labels.
- Contract tests pass where the environment is available, and skipped or failing checks are explicitly documented rather than hidden.
