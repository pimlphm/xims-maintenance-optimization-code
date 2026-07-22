# Sensitivity Analysis Report

This report belongs to the external cost-proxy layer and must not be presented as a fresh RL benchmark table.

## Execution mode

- Current mode: `illustrative_proxy_test_not_main_result`
- Integration target: post-hoc economic audit of existing predictive-maintenance decisions
- Training reward modified: no

## Interpretation

- `cost_saving` reduces intervention willingness and therefore usually suppresses preventive burden at the cost of higher deferred-risk exposure.
- `safety_first` raises failure and HI penalties, which makes earlier intervention more attractive.
- `availability_first` emphasizes service continuity and therefore makes fleet disruption terms dominate.
- `disruption_mode` intentionally stresses spare shortage and constrained maintenance capacity.

## Paper-safe usage

- Use these outputs as transparent sensitivity diagnostics.
- Do not label them as main experimental rollouts unless the same pipeline is rerun on exported real trajectories.

## Files

- `external_economic_support/cost_sensitivity_case1.csv`
- `external_economic_support/cost_sensitivity_case2.csv`
- `external_economic_support/fig_cost_sensitivity_case1.png`
- `external_economic_support/fig_cost_sensitivity_case2.png`
- `external_economic_support/cost_sensitivity_summary.md`
- `external_economic_support/FINAL_EXTERNAL_COST_SUPPORT_REPORT.md`
