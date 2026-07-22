# NASH_STABILITY_AUDIT_FOR_PDM

## Scope

- This module does not solve an exact Nash equilibrium.
- It performs an empirical epsilon-Nash stability audit on the exported maintenance evidence.
- The implemented result is a local one-step unilateral deviation proxy.

## Candidate deviation set

- The strongest reproducible deviation candidate present in both cases is `no maintenance / defer maintenance`.
- The current action comes from the learned governed joint policy.
- The deviation action comes from the matched exported no-maintenance baseline.
- Both actions are treated as shield-compatible because they are explicitly present in the historical export pipeline.

## Utility construction

- Case 1 utility is reconstructed from gross profit, PM cost, failure cost, and the residual HI-risk penalty implied by the proxy reward export.
- Case 2 utility is reconstructed from gross profit, PM cost, failure cost, logistics cost, and the residual HI-risk penalty implied by the proxy reward export.
- Governance profiles reweight the same exported ledger components without altering the underlying rollout history.

## Interpretation rule

- A small gap means the exported no-maintenance deviation does not substantially improve local utility.
- A large gap means the current joint policy leaves a profitable local deferment incentive under that governance profile.
- This should be described as `empirical epsilon-Nash stability` or `approximate Nash-stability audit`, not as an exact equilibrium computation.
- A full Chinese methodology aligned with the current code is exported to `epsilon_nash_methodology_complete_zh.md`.
