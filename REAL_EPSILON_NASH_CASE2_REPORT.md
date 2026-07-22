# REAL_EPSILON_NASH_CASE2_REPORT

## Scope
- Case evaluated: Case 2 multi-agent fleet environment reconstructed from the notebook runtime and real HI repository.
- Optimization type: constrained single-agent best-response training against a frozen QMIX base policy.
- Feasibility discipline: all deviations are selected through the same valid-action mask used by the environment.
- Important boundary: this is a real trained best-response epsilon-Nash audit, but it is still empirical because the best response is approximated with function approximation and finite training episodes.

## Run Setup
- Case 2 root: `<NGAFID_DATA_DIR>`
- HI split used: `train`
- Business profile: `aggressive`
- Base QMIX training episodes: 12
- Best-response training episodes per agent: 18
- Evaluation episodes per policy: 6

## Epsilon-Nash Result
- Empirical epsilon_Nash: 107360.664
- Stability tolerance: 13085.620
- Nash stability rate: 0.333
- Most unstable agent: `Aircraft_3`
- Largest trained best-response gain: 107360.664

## Agent Results

|   agent_id | label      |   base_mean_utility |   br_mean_utility |   utility_gain |   base_mean_reward |   br_mean_reward |   base_mean_fail_cost |   br_mean_fail_cost |   base_mean_pm_cost |   br_mean_pm_cost |   base_global_reward_mean |   br_global_reward_mean |
|-----------:|:-----------|--------------------:|------------------:|---------------:|-------------------:|-----------------:|----------------------:|--------------------:|--------------------:|------------------:|--------------------------:|------------------------:|
|          0 | Aircraft_2 |             -261712 |           -185982 |        75730   |            -261712 |          -185982 |                     0 |                   0 |            2652.29  |           3006.46 |                   -311200 |                 -283069 |
|          1 | Aircraft_3 |             -292726 |           -185366 |       107361   |            -292726 |          -185366 |                     0 |                   0 |            2805.18  |           3060.62 |                   -311200 |                 -259268 |
|          2 | Aircraft_4 |             -142525 |           -180716 |       -38191.2 |            -142525 |          -180717 |                     0 |                   0 |             936.078 |           2735.62 |                   -311200 |                 -331098 |

## Interpretation
- If an agent's best-response gain is near zero, the frozen joint policy is locally stable for that agent under the current feasibility shield and ledger utility.
- If the gain is materially positive, that agent retains an incentive to deviate after genuine unilateral optimization.
- This is stronger than the earlier no-maintenance proxy because the deviating agent is now optimized through repeated learning in the real environment rather than evaluated on a single exported counterfactual.