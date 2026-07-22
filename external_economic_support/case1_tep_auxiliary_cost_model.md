# Case 1 Auxiliary Cost Model

This model provides a normalized techno-economic proxy ledger for the Tennessee Eastman / multi-plant maintenance setting.

## Design principle

- Do not pretend to recover proprietary plant accounting.
- Preserve ledger transparency for production value, downtime, maintenance burden, stockout pressure, and health-risk escalation.
- Keep every coefficient configurable in YAML.

## Ledger terms

1. `gross_operating_value`
2. `production_loss_cost`
3. `preventive_maintenance_cost`
4. `corrective_maintenance_cost`
5. `failure_shutdown_cost`
6. `logistics_coordination_cost`
7. `shared_crew_cost`
8. `spare_stockout_cost`
9. `deferred_maintenance_risk_cost`
10. `hi_risk_penalty`
11. `net_system_value`

## Interpretation

- `gross_operating_value` rewards kept production.
- `production_loss_cost` converts downtime and lower uptime into lost value.
- `preventive_maintenance_cost` grows from `minor` to `perfect`.
- `corrective_maintenance_cost` and `failure_shutdown_cost` spike under `emergency` or failure.
- `logistics_coordination_cost` and `shared_crew_cost` scale with concurrent work.
- `spare_stockout_cost` makes inventory infeasibility auditable.
- `deferred_maintenance_risk_cost` and `hi_risk_penalty` preserve health-risk visibility even when no enterprise cost book exists.

## Important limitation

These values are normalized techno-economic proxy values, not plant-specific accounting data.
