# Integration Plan With Existing Reward Ledger

## Current reward-ledger locations

- Notebook cell 115 reconstructs scalar reward from `gross_profit`, `logistics_cost`, `pm_cost`, `fail_cost`, `stockout_cost`, `hi_penalty`, `risk_penalty`, and `early_budget_penalty`.
- Notebook cells 152, 157, 158, and 160 define the audit vignette, ledger-aligned DQN heads, governance-conditioned weighting, and environment factory assumptions.
- Notebook cells 39-63 and 196-284 generate ledger and governance figures from historical or replayed outputs.

## Current ledger terms already present

- `gross_profit`
- `logistics_cost`
- `pm_cost`
- `fail_cost`
- `stockout_cost`
- `hi_penalty`
- `risk_penalty`
- `early_budget_penalty`

## Missing economic terms relative to the external proxy layer

Case 1 additions:
- `production_loss_cost`
- `corrective_maintenance_cost`
- `failure_shutdown_cost`
- `shared_crew_cost`
- `deferred_maintenance_risk_cost`

Case 2 additions:
- `availability_value`
- `scheduled_service_value`
- `facility_occupation_cost`
- `facility_queue_delay_cost`
- `flight_delay_cost`
- `cancellation_or_mission_loss`

## Safest insertion strategy

1. Preserve the existing training reward and environment reward function unchanged by default.
2. Export step-wise or episode-wise trajectory summaries from current evaluation wrappers when available.
3. Apply `case1_tep_cost_proxy.py` and `case2_fleet_cost_proxy.py` post hoc to those trajectories.
4. Use the external proxy outputs for:
   - audit tables,
   - sensitivity analysis,
   - claim-evidence mapping,
   - limitation-aware paper figures.
5. Only enable training-time reward modification behind an explicit config gate.

## Recommended config gate

```yaml
use_external_cost_proxy: false
external_cost_proxy_mode: posthoc
```

Supported modes:
- `disabled`
- `posthoc`
- `training_reward_experimental`

## Strict interpretation

The external proxy layer should be reported as post-hoc decision support unless a separate experimental section explicitly documents a controlled training-reward change.
