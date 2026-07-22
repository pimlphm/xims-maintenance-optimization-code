# Maintenance Implementation Gap Model

## Definitions

- Maintenance ambition: the intervention preferred if resources, spares, cooldown limits, and facility congestion were absent.
- Executable maintenance: the intervention actually taken after feasibility shielding.
- Implementation gap: the measurable difference between the desired and executed intervention streams.

## Metrics

1. `blocked_intervention_count`
2. `delayed_intervention_count`
3. `capacity_block_count`
4. `spare_block_count`
5. `cooldown_block_count`
6. `budget_block_count`
7. `accumulated_hi_risk_due_to_gap`
8. `economic_loss_due_to_gap`
9. `gap_rate`
10. `gap_severity_score`

## Interpretation

This model should be reported as a transparency layer on top of the existing GSL-DQN logic. It does not prove that a decision is globally optimal; it exposes where operational constraints prevent the chosen strategic action from being executed.
