# EXACT_STAGE_MIXED_NASH_CASE1

## Scope
- Object solved: exact finite one-step stage game induced by the real simulator at the audited trigger state for `case1`.
- Equilibrium notion: exact mixed-strategy Nash equilibrium obtained from symbolic support indifference equations and verified against every original action in the full enumerated stage game.
- Important boundary: this is not an exact Nash certificate for the original continuous-state, long-horizon stochastic game. It is exact for the finite stage game extracted from that simulator state.

## Inputs
- Source simulator root: `<TEP_CASE_DIR>`
- Shared HI root: `<CASE2_ASCII_DIR>`
- Enumerated stage profile source: `<OPTIMIZATION_PROJECT_ROOT>/exact_stage_nash_case1_profiles.csv`
- Full action counts: `{0: 10, 1: 10, 2: 6}`
- Solved support actions: `[[4, 8], [0, 1], [4, 7]]`

## Exact Mixed Nash Certificate
- Support sizes: `[2, 2, 2]`
- Maximum profitable unilateral deviation gain over all original actions: `0.000000000000e+00`
- Closest off-support deviation gain: `-1.042473418160`

### Support Probabilities

|   agent_id | label   |   action |   probability_approx | probability_expr                                                                                                                                                                                                                                           |
|-----------:|:--------|---------:|---------------------:|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
|          0 | Plant_2 |        4 |             0.826991 | sqrt(134604542016458417069156822736267922433092323533167188015153055111333515407710409774792893849)/42592052136293256261800026189970187428431610866 + 23621341181689426840401731031763447465823110039/42592052136293256261800026189970187428431610866      |
|          0 | Plant_2 |        8 |             0.173009 | 18970710954603829421398295158206739962608500827/42592052136293256261800026189970187428431610866 - sqrt(134604542016458417069156822736267922433092323533167188015153055111333515407710409774792893849)/42592052136293256261800026189970187428431610866      |
|          1 | Plant_3 |        0 |             0.698505 | 5*sqrt(134604542016458417069156822736267922433092323533167188015153055111333515407710409774792893849)/259909114639371628896512688605609100424867163529 + 123538248954267863803594016479528987684024370869/259909114639371628896512688605609100424867163529 |
|          1 | Plant_3 |        1 |             0.301495 | 136370865685103765092918672126080112740842792660/259909114639371628896512688605609100424867163529 - 5*sqrt(134604542016458417069156822736267922433092323533167188015153055111333515407710409774792893849)/259909114639371628896512688605609100424867163529 |
|          2 | Plant_4 |        4 |             0.793318 | sqrt(134604542016458417069156822736267922433092323533167188015153055111333515407710409774792893849)/68703168272879399118589301205570124579401088593 + 42901541970197147646173765820448599036328817287/68703168272879399118589301205570124579401088593      |
|          2 | Plant_4 |        7 |             0.206682 | 25801626302682251472415535385121525543072271306/68703168272879399118589301205570124579401088593 - sqrt(134604542016458417069156822736267922433092323533167188015153055111333515407710409774792893849)/68703168272879399118589301205570124579401088593      |

### Best-Response Sets At The Exact Mixed Equilibrium

|   agent_id | label   | best_response_actions   |   equilibrium_payoff |
|-----------:|:--------|:------------------------|---------------------:|
|          0 | Plant_2 | (4, 8)                  |              57.4347 |
|          1 | Plant_3 | (0, 1)                  |              53.7417 |
|          2 | Plant_4 | (4, 7)                  |              61.8502 |

### Full-Action Deviation Audit

|   agent_id | label   |   action |   probability_value |   expected_payoff_value |   equilibrium_payoff_value |   deviation_gain_value | is_support_action   | is_best_response   |
|-----------:|:--------|---------:|--------------------:|------------------------:|---------------------------:|-----------------------:|:--------------------|:-------------------|
|          0 | Plant_2 |        0 |            0        |                 45.3973 |                    57.4347 |              -12.0374  | False               | False              |
|          0 | Plant_2 |        1 |            0        |                 39.9401 |                    57.4347 |              -17.4946  | False               | False              |
|          0 | Plant_2 |        2 |            0        |                 42.1472 |                    57.4347 |              -15.2875  | False               | False              |
|          0 | Plant_2 |        3 |            0        |                 43.8384 |                    57.4347 |              -13.5963  | False               | False              |
|          0 | Plant_2 |        4 |            0.826991 |                 57.4347 |                    57.4347 |                0       | True                | True               |
|          0 | Plant_2 |        5 |            0        |                 53.6425 |                    57.4347 |               -3.79219 | False               | False              |
|          0 | Plant_2 |        6 |            0        |                 52.1971 |                    57.4347 |               -5.23758 | False               | False              |
|          0 | Plant_2 |        7 |            0        |                 52.1241 |                    57.4347 |               -5.31056 | False               | False              |
|          0 | Plant_2 |        8 |            0.173009 |                 57.4347 |                    57.4347 |                0       | True                | True               |
|          0 | Plant_2 |        9 |            0        |                 50.873  |                    57.4347 |               -6.56175 | False               | False              |
|          1 | Plant_3 |        0 |            0.698505 |                 53.7417 |                    53.7417 |                0       | True                | True               |
|          1 | Plant_3 |        1 |            0.301495 |                 53.7417 |                    53.7417 |                0       | True                | True               |
|          1 | Plant_3 |        2 |            0        |                 52.6992 |                    53.7417 |               -1.04247 | False               | False              |
|          1 | Plant_3 |        3 |            0        |                 51.1697 |                    53.7417 |               -2.572   | False               | False              |
|          1 | Plant_3 |        4 |            0        |                 50.8176 |                    53.7417 |               -2.92413 | False               | False              |
|          1 | Plant_3 |        5 |            0        |                 52.0834 |                    53.7417 |               -1.65828 | False               | False              |
|          1 | Plant_3 |        6 |            0        |                 50.3311 |                    53.7417 |               -3.41056 | False               | False              |
|          1 | Plant_3 |        7 |            0        |                 49.3231 |                    53.7417 |               -4.41856 | False               | False              |
|          1 | Plant_3 |        8 |            0        |                 52.0229 |                    53.7417 |               -1.71883 | False               | False              |
|          1 | Plant_3 |        9 |            0        |                 51.8672 |                    53.7417 |               -1.87453 | False               | False              |
|          2 | Plant_4 |        0 |            0        |                 46.8732 |                    61.8502 |              -14.9771  | False               | False              |
|          2 | Plant_4 |        1 |            0        |                 43.7549 |                    61.8502 |              -18.0954  | False               | False              |
|          2 | Plant_4 |        2 |            0        |                 44.1169 |                    61.8502 |              -17.7333  | False               | False              |
|          2 | Plant_4 |        3 |            0        |                 50.2588 |                    61.8502 |              -11.5914  | False               | False              |
|          2 | Plant_4 |        4 |            0.793318 |                 61.8502 |                    61.8502 |                0       | True                | True               |
|          2 | Plant_4 |        7 |            0.206682 |                 61.8502 |                    61.8502 |                0       | True                | True               |
