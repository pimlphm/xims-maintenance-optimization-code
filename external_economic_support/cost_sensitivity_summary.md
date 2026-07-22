# Cost Sensitivity Summary

- Result class: `illustrative_proxy_test_not_main_result`
- Reason: fresh step-wise exported evaluation trajectories are not yet available in the current standalone wrapper, so the sensitivity runner falls back to explicit diagnostic examples.

## Case 1 scenario means

- `availability_first`: mean net_system_value = -5.8018
- `baseline_normalized`: mean net_system_value = -6.1088
- `cost_saving`: mean net_system_value = -6.1692
- `disruption_mode`: mean net_system_value = -9.3774
- `safety_first`: mean net_system_value = -8.0347

## Case 2 scenario means

- `availability_first`: mean net_system_value = 2.9979
- `baseline_normalized`: mean net_system_value = -0.1342
- `cost_saving`: mean net_system_value = -1.3665
- `disruption_mode`: mean net_system_value = -4.4005
- `safety_first`: mean net_system_value = -1.1312

## Implementation-gap diagnostic example

- `blocked_intervention_count`: 4
- `delayed_intervention_count`: 3
- `capacity_block_count`: 1
- `spare_block_count`: 1
- `cooldown_block_count`: 1
- `budget_block_count`: 1
- `accumulated_hi_risk_due_to_gap`: 2.34
- `economic_loss_due_to_gap`: 2.2
- `gap_rate`: 0.666667
- `gap_severity_score`: 1.622667
