# Paper Results Summary

## Executive Summary
- The original project is a single executed notebook with rich embedded outputs but missing external code and data dependencies.
- Historical notebook evidence supports the existence of Case 1, Case 2, governance, ablation, and figure-generation logic.
- A fresh reproducibility run is currently blocked before Case 1 bootstrap because the hard-coded historical dependency roots are absent.
- Leakage risk is non-trivial for Case 2 because the notebook explicitly loads sample-level split artifacts.
- Dynamic multi-round governance should not be overclaimed: the notebook itself warns that the multi-shot mode is not top by final return or governance score.

## Historical Notebook Metrics
- Robustness cell reports mean=7472.316, std=190.312, seeds=[0, 1, 2, 3, 4].
- Framework ablation tables are available as historical notebook outputs and are preserved in the generated CSV summaries.

## LaTeX-Ready Paragraphs

### Predictive Loop Engineering Setup
We organize the maintenance workflow as a closed-loop engineering system in which a frozen HI backbone first converts observations into health evidence, a feasibility shield constrains actions using cooldown, capacity, and governance rules, and a governance-conditioned value function selects actions whose scalar reward remains reconstructable from ledger terms. This framing preserves the GSL-DQN method while making each control stage explicitly auditable and scriptable.

### Reproducibility and Leakage Control
All predictive-loop artifacts are now routed through a timestamped output directory with environment capture, dependency scans, and blocker-aware logs. However, the present code snapshot is not yet self-contained because the notebook references external data and modules through hard-coded historical paths, and the Case 2 pipeline still exposes sample-level split artifacts that should be replaced by aircraft-level or trajectory-level partitions before strong generalization claims are made.

### Governance Sensitivity
The notebook contains embedded historical summaries for dynamic multi-round governance across profit, cost, safety, and recovery phases, showing that governance weights shift meaningfully with operational context. These results are best presented as historical notebook evidence rather than fresh rerun evidence until the external dependencies are restored and the profiles can be re-executed from the new predictive-loop wrappers.

### Audit Vignette
An auditable vignette should report, for each selected decision step, the HI or RUL state, the valid action set, the chosen action, the mask reason, and the ledger decomposition of reward. The current notebook already prints a Case 1 example window, which is preserved in the generated audit vignette file; the next reproducibility milestone is to export the same structure for both cases directly from standalone evaluation scripts instead of notebook-only outputs.

### Limitations
The present evidence package is conservative by design. It preserves and catalogs historical notebook outputs, but it does not claim a fresh full rerun because the required external modules, weights, and raw datasets are incomplete in the current environment. Dynamic-governance superiority should therefore be framed as exploratory, and Case 2 leakage control should be treated as unresolved until split regeneration is complete.
