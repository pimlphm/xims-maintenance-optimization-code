# ABSTRACT_GLOBAL_EXACT_NASH_CASE1

## Scope
- Solved object: finite-state, finite-action, finite-support discounted stochastic game abstracted from the real simulator.
- Equilibrium notion: exact pure stationary Nash equilibrium on the abstract game.
- Exactness boundary: exact for this abstract game only; not exact for the original continuous game.

## Real Roots
- Case root: `<TEP_CASE_DIR>`
- Shared HI root: `<CASE2_ASCII_DIR>`

## Abstract Game Definition
- Reachable abstract states from the audited initial state: `['due', 'critical']`
- Initial abstract state: `due`
- Macro actions per agent: `{0: 'wait', 1: 'service'}`
- Shock support: `[('low', '1/4'), ('mid', '1/2'), ('high', '1/4')]`
- Discount factor: `99/100`

### Reachable States

| case_name   | state_name   | state_description                                                                  |   trace_length |   min_hi |   mean_hi |   request_count |   backlog_total |   budget_ratio |   any_fail |
|:------------|:-------------|:-----------------------------------------------------------------------------------|---------------:|---------:|----------:|----------------:|----------------:|---------------:|-----------:|
| case1       | due          | Maintenance request zone is active, but backlog/budget pressure is still moderate. |              0 | 0.558148 |  0.696118 |               7 |               0 |      0         |          0 |
| case1       | critical     | Failure-near or down-state regime with immediate reliability danger.               |              1 | 0.556648 |  0.707795 |               8 |               0 |      0.0666667 |          1 |

### Exact Pure Stationary Nash Result
- Number of exact pure stationary equilibria found: `1`
- Selected primary equilibrium (welfare-max among exact pure equilibria): `(0, 3, 1)`
- Exact utilities from the initial abstract state: `('145615969/31250', '21334820963/4000000', '5299160147/1000000')`

### Equilibrium Policy Table

| case_name   |   equilibrium_id | profile   | agent_0_utility_expr   | agent_1_utility_expr   | agent_2_utility_expr   |   agent_0_utility_value |   agent_1_utility_value |   agent_2_utility_value |   agent_0_gain_expr |   agent_1_gain_expr |   agent_2_gain_expr | agent_0_strategy_label   | agent_0_due   | agent_0_critical   | agent_1_strategy_label         | agent_1_due   | agent_1_critical   | agent_2_strategy_label      | agent_2_due   | agent_2_critical   |
|:------------|-----------------:|:----------|:-----------------------|:-----------------------|:-----------------------|------------------------:|------------------------:|------------------------:|--------------------:|--------------------:|--------------------:|:-------------------------|:--------------|:-------------------|:-------------------------------|:--------------|:-------------------|:----------------------------|:--------------|:-------------------|
| case1       |                1 | (0, 3, 1) | 145615969/31250        | 21334820963/4000000    | 5299160147/1000000     |                 4659.71 |                 5333.71 |                 5299.16 |                   0 |                   0 |                   0 | due:wait | critical:wait | wait          | wait               | due:service | critical:service | service       | service            | due:wait | critical:service | wait          | service            |

### Expected Kernel Rows

| case_name   | state_name   | macro_joint_action   | macro_joint_action_label             | next_state   | transition_probability   |   transition_probability_value |   expected_agent_0_reward |   expected_agent_1_reward |   expected_agent_2_reward | expected_agent_0_reward_expr   | expected_agent_1_reward_expr   | expected_agent_2_reward_expr   |
|:------------|:-------------|:---------------------|:-------------------------------------|:-------------|:-------------------------|-------------------------------:|--------------------------:|--------------------------:|--------------------------:|:-------------------------------|:-------------------------------|:-------------------------------|
| case1       | due          | (0, 0, 0)            | A0:wait | A1:wait | A2:wait          | due          | 1/1                      |                              1 |                   46.5849 |                   48.2157 |                   45.9054 | 46584941/1000000               | 192862991/4000000              | 22952713/500000                |
| case1       | due          | (0, 0, 1)            | A0:wait | A1:wait | A2:service       | critical     | 1/1                      |                              1 |                   46.5849 |                   48.2157 |                   45.207  | 46584941/1000000               | 192862991/4000000              | 180827847/4000000              |
| case1       | due          | (0, 1, 0)            | A0:wait | A1:service | A2:wait       | critical     | 1/1                      |                              1 |                   46.5849 |                   53.1682 |                   45.9054 | 46584941/1000000               | 26584087/500000                | 22952713/500000                |
| case1       | due          | (0, 1, 1)            | A0:wait | A1:service | A2:service    | critical     | 1/1                      |                              1 |                   46.5849 |                   53.1682 |                   45.207  | 46584941/1000000               | 26584087/500000                | 180827847/4000000              |
| case1       | due          | (1, 0, 0)            | A0:service | A1:wait | A2:wait       | critical     | 1/1                      |                              1 |                   45.8861 |                   48.2157 |                   45.9054 | 183544449/4000000              | 192862991/4000000              | 22952713/500000                |
| case1       | due          | (1, 0, 1)            | A0:service | A1:wait | A2:service    | critical     | 1/1                      |                              1 |                   45.8861 |                   48.2157 |                   45.207  | 183544449/4000000              | 192862991/4000000              | 180827847/4000000              |
| case1       | due          | (1, 1, 0)            | A0:service | A1:service | A2:wait    | critical     | 1/1                      |                              1 |                   45.8861 |                   53.1682 |                   45.9054 | 183544449/4000000              | 26584087/500000                | 22952713/500000                |
| case1       | due          | (1, 1, 1)            | A0:service | A1:service | A2:service | critical     | 1/1                      |                              1 |                   45.8861 |                   53.1682 |                   45.207  | 183544449/4000000              | 26584087/500000                | 180827847/4000000              |
| case1       | critical     | (0, 0, 0)            | A0:wait | A1:wait | A2:wait          | due          | 1/1                      |                              1 |                   46.5972 |                   48.4028 |                   46.1024 | 46597233/1000000               | 48402773/1000000               | 184409607/4000000              |
| case1       | critical     | (0, 0, 1)            | A0:wait | A1:wait | A2:service       | critical     | 1/1                      |                              1 |                   46.5972 |                   48.4028 |                   53.0632 | 46597233/1000000               | 48402773/1000000               | 53063179/1000000               |
| case1       | critical     | (0, 1, 0)            | A0:wait | A1:service | A2:wait       | critical     | 1/1                      |                              1 |                   46.5972 |                   53.3388 |                   46.1024 | 46597233/1000000               | 213355033/4000000              | 184409607/4000000              |
| case1       | critical     | (0, 1, 1)            | A0:wait | A1:service | A2:service    | critical     | 1/1                      |                              1 |                   46.5972 |                   53.3388 |                   53.0632 | 46597233/1000000               | 213355033/4000000              | 53063179/1000000               |
| case1       | critical     | (1, 0, 0)            | A0:service | A1:wait | A2:wait       | critical     | 1/1                      |                              1 |                   45.8988 |                   48.4028 |                   46.1024 | 183595073/4000000              | 48402773/1000000               | 184409607/4000000              |
| case1       | critical     | (1, 0, 1)            | A0:service | A1:wait | A2:service    | critical     | 1/1                      |                              1 |                   45.8988 |                   48.4028 |                   53.0632 | 183595073/4000000              | 48402773/1000000               | 53063179/1000000               |
| case1       | critical     | (1, 1, 0)            | A0:service | A1:service | A2:wait    | critical     | 1/1                      |                              1 |                   45.8988 |                   53.3388 |                   46.1024 | 183595073/4000000              | 213355033/4000000              | 184409607/4000000              |
| case1       | critical     | (1, 1, 1)            | A0:service | A1:service | A2:service | critical     | 1/1                      |                              1 |                   45.8988 |                   53.3388 |                   53.0632 | 183595073/4000000              | 213355033/4000000              | 53063179/1000000               |
