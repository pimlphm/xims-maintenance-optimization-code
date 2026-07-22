# Audit Vignette Case 1

## Provenance
- Source: notebook cell 152 embedded historical audit output.
- Status: historical notebook output, not a newly reproduced run.

```text
Step | HI (min) | valid_set | chosen | mask_reason | r | ledger_summary
--------------------------------------------------------------------------------
   1 | 0.998   | [0] |  0 | {'preventive': [], '... | 48.001 | gross_profit=5065.8 logistics_cost=442.9 pm_cost=0.0 fail_cost=0.0
   2 | 0.996   | [0] |  0 | {'preventive': [], '... | 31.123 | gross_profit=3420.6 logistics_cost=513.9 pm_cost=0.0 fail_cost=0.0
   3 | 0.995   | [0] |  0 | {'preventive': [], '... | 45.547 | gross_profit=4883.1 logistics_cost=547.3 pm_cost=0.0 fail_cost=0.0
   4 | 0.993   | [0] |  0 | {'preventive': [], '... | 40.005 | gross_profit=4356.1 logistics_cost=592.6 pm_cost=0.0 fail_cost=0.0
   5 | 0.991   | [0] |  0 | {'preventive': [], '... | 35.524 | gross_profit=3942.2 logistics_cost=649.6 pm_cost=0.0 fail_cost=0.0
   6 | 0.989   | [0] |  0 | {'preventive': [], '... | 45.042 | gross_profit=4912.6 logistics_cost=680.6 pm_cost=0.0 fail_cost=0.0
   7 | 0.987   | [0] |  0 | {'preventive': [], '... | 42.303 | gross_profit=4660.3 logistics_cost=716.8 pm_cost=0.0 fail_cost=0.0
   8 | 0.985   | [0] |  0 | {'preventive': [], '... | 52.985 | gross_profit=5732.9 logistics_cost=724.0 pm_cost=0.0 fail_cost=0.0
   9 | 0.982   | [0] |  0 | {'preventive': [], '... | 43.142 | gross_profit=4767.5 logistics_cost=755.5 pm_cost=0.0 fail_cost=0.0
  10 | 0.981   | [0] |  0 | {'preventive': [], '... | 51.811 | gross_profit=5639.7 logistics_cost=764.4 pm_cost=0.0 fail_cost=0.0
  11 | 0.979   | [0] |  0 | {'preventive': [], '... | 38.599 | gross_profit=4344.1 logistics_cost=806.9 pm_cost=0.0 fail_cost=0.0
  12 | 0.977   | [0] |  0 | {'preventive': [], '... | 30.662 | gross_profit=3589.1 logistics_cost=871.5 pm_cost=0.0 fail_cost=0.0

Conclusion (example): Why choose minor instead of major now? In the short-term, a major action causes more downtime/logistics, resulting in a worse net outcome in the ledger.
```
