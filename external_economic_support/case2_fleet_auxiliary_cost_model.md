# Case 2 Auxiliary Cost Model

This model provides a normalized techno-economic proxy ledger for fleet-scale aircraft maintenance and dispatch coordination.

## Design principle

- Keep health realism, delay realism, and fleet capacity realism separate from proprietary airline accounting.
- Use public maintenance-expense and delay references only as anchors for relative ordering and sensitivity.
- Keep all coefficients configurable in YAML and mark post-hoc outputs clearly.

## Ledger terms

1. `availability_value`
2. `scheduled_service_value`
3. `preventive_maintenance_cost`
4. `corrective_maintenance_cost`
5. `failure_cost`
6. `facility_occupation_cost`
7. `facility_queue_delay_cost`
8. `flight_delay_cost`
9. `cancellation_or_mission_loss`
10. `spare_stockout_cost`
11. `deferred_maintenance_risk_cost`
12. `hi_risk_penalty`
13. `net_system_value`

## Interpretation

- `availability_value` and `scheduled_service_value` represent the benefit of keeping aircraft mission-capable.
- `preventive_maintenance_cost` and `corrective_maintenance_cost` preserve the difference between routine and failure-driven action.
- `facility_occupation_cost` and `facility_queue_delay_cost` expose constrained maintenance capacity.
- `flight_delay_cost` and `cancellation_or_mission_loss` connect maintenance choices to service disruption.
- `spare_stockout_cost`, `deferred_maintenance_risk_cost`, and `hi_risk_penalty` keep execution gaps auditable.

## Important limitation

Use external evidence only to support reasonable parameter ranges. Do not claim exact airline-specific cost values unless the source explicitly supports that.
