# Leakage Audit Report

## Scope
- Audit basis: static notebook inspection, embedded historical outputs, and targeted file search under `<DATA_ROOT>`.
- Audit limitation: the project is not currently self-contained, so no fresh end-to-end reproduction could be completed before this report.

## Findings
1. Case 2 split protocol is a material leakage risk.
   The notebook loads `train_pairs_sample_split_*`, `val_pairs_sample_split_*`, and `test_pairs_sample_split_*` artifacts in cell 102. That naming indicates sample-level stratified splitting rather than aircraft-level or sequence-level splitting.
2. Case 1 split protocol is not auditable from the current on-disk project state.
   The original notebook references `teps.h5` and external preprocessing code, but the referenced data and modules are missing from the current environment.
3. Figure provenance is mixed.
   Cell 166 explicitly reports that it is reusing cached episode-level benchmark logs before rendering Block 4-10 outputs.
4. Claim-evidence execution is not clean.
   Cell 115 reports a broadcasting error inside the claim-to-evidence pipeline.
5. Notebook contract coverage is incomplete.
   Cell 305 reports missing governance chain scope and a failed DoD checklist.

## Evidence Pointers
- Case 2 sample-level split loader: notebook cell 102.
- Cached plot replay: notebook cell 166 output (`reusing cached episode-level benchmark logs`).
- Claim-evidence execution error: notebook cell 115 output.
- Embedded robustness note: cell 150 reports mean/std across seeds 7472.316 +/- 190.312 for seeds [0, 1, 2, 3, 4].

## Missing Dependencies Blocking Stronger Audit
- Case 1 missing items: 0
- Case 2 missing items: 3

## Recommended Minimum Fixes
1. Replace Case 2 sample-level split artifacts with asset-level or trajectory-level splits and export split manifests.
2. Externalize the historical Case 1 and Case 2 dependency roots into config instead of notebook cell state.
3. Require every figure to declare its input CSV/JSON artifacts and reject cached notebook-only render paths during evaluation.
4. Move notebook contract checks into standalone tests that run before any plot generation.

## Conclusion
Current evidence is sufficient to preserve historical notebook outputs, but not sufficient to claim a fresh leakage-controlled reproduction. Case 2 should be treated as leakage-risky until its split artifacts are rebuilt at aircraft or sequence level, and Case 1 should be treated as unverified because its referenced preprocessing/data assets are absent.
