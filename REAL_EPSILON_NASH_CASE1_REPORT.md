# REAL_EPSILON_NASH_CASE1_REPORT

## Scope
- Case evaluated: Case 1 multi-plant CTDE game reconstructed from the notebook runtime, the Case 1 process model, and the shared HI repository used by the notebook benchmark pipeline.
- Optimization type: constrained single-agent best-response training against a frozen QMIX base policy.
- Feasibility discipline: all deviations are selected through the same valid-action mask used by the environment.
- Important boundary: this is a real trained best-response epsilon-Nash audit, but it is still empirical because the best response is approximated with function approximation and finite training episodes.
- Interpretation boundary: the original notebook's reported Case 1 primary benchmark is single-agent DQN. This audit upgrades Case 1 into the notebook's available multi-plant CTDE game so a genuine Nash-style deviation test becomes well-defined.

## Run Setup
- Case 1 root: `<TEP_CASE_DIR>`
- Shared HI repo root: `<NGAFID_DATA_DIR>`
- HI split used: `train`
- Business profile: `aggressive`
- Base QMIX training episodes: 12
- Best-response training episodes per agent: 18
- Evaluation episodes per policy: 6

## Epsilon-Nash Result
- Empirical epsilon_Nash: 426614.036
- Stability tolerance: 28239.945
- Nash stability rate: 0.333
- Most unstable agent: `Plant_3`
- Largest trained best-response gain: 426614.036

## Agent Results

|   agent_id | label   |   base_mean_utility |   br_mean_utility |   utility_gain |   base_mean_reward |   br_mean_reward |   base_mean_fail_cost |   br_mean_fail_cost |   base_mean_pm_cost |   br_mean_pm_cost |   base_global_reward_mean |   br_global_reward_mean |
|-----------:|:--------|--------------------:|------------------:|---------------:|-------------------:|-----------------:|----------------------:|--------------------:|--------------------:|------------------:|--------------------------:|------------------------:|
|          0 | Plant_2 |             -564799 |           -352003 |         212796 |            -564799 |          -352003 |                     0 |                   0 |               0     |           3002.29 |                   -890893 |                 -801874 |
|          1 | Plant_3 |             -871515 |           -444901 |         426614 |            -871515 |          -444901 |                     0 |                   0 |               0     |           3068.96 |                   -890893 |                 -683962 |
|          2 | Plant_4 |             -564444 |           -764084 |        -199639 |            -564444 |          -764084 |                   500 |                 500 |             581.487 |           4148.12 |                   -890893 |                 -979662 |

## Interpretation
- If an agent's best-response gain is near zero, the frozen joint policy is locally stable for that plant under the current feasibility shield and ledger utility.
- If the gain is materially positive, that plant retains an incentive to deviate after genuine unilateral optimization.
- This is a true multi-agent Case 1 deviation audit, stronger than the earlier proxy stepwise no-maint comparison.
