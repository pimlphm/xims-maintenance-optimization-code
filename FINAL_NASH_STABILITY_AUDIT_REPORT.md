# FINAL_NASH_STABILITY_AUDIT_REPORT

## Status

1. Exact Nash equilibrium solved: No.
2. Empirical epsilon-Nash stability evaluated: Yes.
3. Audit type: local one-step unilateral deviation proxy using the observed no-maintenance counterfactual.
4. Feasibility policy: the current action and the matched no-maintenance deviation are both taken from the exported shield-compatible evidence bundle.
5. Baseline-algorithm comparison status: not re-estimated from step-level exports for DQN / QMIX / IQL / VDN / MAPPO because those baseline rollouts were not exported at the same per-step local-utility granularity.

## Case 1

- Governance profiles tested: baseline, availability-first, cost-saving, safety-first, disruption-mode.
- Maximum Nash gap: 7165.775 under `safety-first`.
- Mean Nash gap across profiles: 130.087.
- Mean Nash-stability rate across profiles: 0.944.
- Most unstable agent: `stripper` at step `2`.
- Most common profitable deviation: `False`.
- Positive failure-risk rate under profitable deviations: 0.981.
- Resource-discipline result: the exported no-maintenance deviation does not create new resource violations; it typically reduces simultaneous maintenance load.

## Case 2

- Governance profiles tested: baseline, availability-first, cost-saving, safety-first, disruption-mode.
- Maximum Nash gap: 716488.438 under `cost-saving`.
- Mean Nash gap across profiles: 80501.785.
- Mean Nash-stability rate across profiles: 0.678.
- Most unstable agent: `Aircraft_4` at step `119`.
- Most common profitable deviation: `False`.
- Positive failure-risk rate under profitable deviations: 0.747.
- Resource-discipline result: the exported no-maintenance deviation does not create new resource violations; it typically reduces simultaneous maintenance load.

## Recommended paper claim

The learned governed maintenance policy is further evaluated through an empirical epsilon-Nash stability audit. By freezing the actions of all other decision units and estimating unilateral gains for a matched no-maintenance deviation under the same exported feasibility frame and governance-conditioned ledger, the audit quantifies whether local units retain incentives to deviate from the joint policy. This provides a strategic-stability perspective complementary to cumulative reward and failure-cost evaluation, while remaining explicitly distinct from an exact equilibrium solver.

## Limitation

- The present audit is a lower-bound local deviation test over the observed candidate set `{current action, no maintenance}`.
- It is therefore a conservative strategic-stability probe, not a full best-response or Nash-Q computation.
- Step-level local rollouts for benchmark baselines were not exported, so cross-algorithm Nash-stability ranking remains unresolved in this reproducibility package.