# Audit Vignette Case 2

## Provenance
- Source: notebook cell 27 embedded historical rollout table.
- Limitation: this is a rollout slice, not a full fresh audit export with mask reasons and Q-values.

|   step | aircraft_id   |   gross_profit |   pm_cost |   fail_cost |   logistics_cost |   hi_mean |   net_reward_journal |   net_reward_proxy |   maintenance_applied | pm_action                             |
|-------:|:--------------|---------------:|----------:|------------:|-----------------:|----------:|---------------------:|-------------------:|----------------------:|:--------------------------------------|
|      0 | Aircraft_2    |        6169.07 |   325     |           0 |          239.554 |  0.749761 |              5843.93 |            5604.38 |                     1 | major(Perfect Maintenance)_Compressor |
|      0 | Aircraft_3    |        4632.21 |   325     |           0 |          281.269 |  0.729506 |              4307.08 |            4025.81 |                     1 | major(Perfect Maintenance)_Compressor |
|      0 | Aircraft_4    |        5644.06 |   125     |           0 |          253.804 |  0.740162 |              5519    |            5265.19 |                     1 | minor(Minor Maintenance)_Compressor   |
|      1 | Aircraft_2    |        6416.23 |   256.487 |           0 |           56.086 |  0.790837 |              6159.64 |            6103.55 |                     1 | major(Perfect Maintenance)_Separator  |
|      1 | Aircraft_3    |        6060.6  |   256.487 |           0 |          109.649 |  0.779168 |              5804.06 |            5694.41 |                     1 | major(Perfect Maintenance)_Separator  |
|      1 | Aircraft_4    |        6549.83 |   256.487 |           0 |           67.46  |  0.765211 |              6293.25 |            6225.79 |                     1 | major(Perfect Maintenance)_Separator  |
|      2 | Aircraft_2    |        1414.7  |   188.686 |           0 |        10620.9   |  0.833241 |              1226.01 |           -9394.92 |                     1 | major(Perfect Maintenance)_Stripper   |
|      2 | Aircraft_3    |        3307.19 |   188.686 |           0 |         5298.53  |  0.814941 |              3118.5  |           -2180.02 |                     1 | major(Perfect Maintenance)_Stripper   |
|      2 | Aircraft_4    |        1806.11 |   188.686 |           0 |        10457     |  0.805496 |              1617.42 |           -8839.59 |                     1 | major(Perfect Maintenance)_Stripper   |
|      3 | Aircraft_2    |        5084.23 |     0     |           0 |         9460.11  |  0.832603 |              5084.23 |           -4375.88 |                     0 | False                                 |
|      3 | Aircraft_3    |        4892.65 |     0     |           0 |         2533.45  |  0.814356 |              4892.65 |            2359.2  |                     0 | False                                 |
|      3 | Aircraft_4    |        4667.82 |     0     |           0 |        13344.1   |  0.804414 |              4667.82 |           -8676.3  |                     0 | False                                 |

## Interpretation
- The historical slice shows aircraft-level maintenance interventions and large logistics swings, which is enough to illustrate the fleet-level closed-loop structure.
- A proper fresh audit vignette still requires a reproducible export of valid action sets, mask reasons, and chosen-action explanations from the standalone evaluation wrapper.
