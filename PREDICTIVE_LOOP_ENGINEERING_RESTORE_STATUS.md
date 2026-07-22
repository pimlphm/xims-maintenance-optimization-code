# Predictive Loop Engineering Restore Status

Generated: 2026-06-16

## Restore decision

The active methodology is restored to the original Predictive Loop Engineering version.

The main paper narrative should use:
- HI-driven predictive maintenance;
- feasibility shielding;
- governance-conditioned decision logic;
- ledger-aligned reward explanation;
- cross-case evaluation on Case 1 and Case 2;
- honest reproducibility and leakage audit boundaries.

The Nash, exact-stage-game, and abstract-stochastic-game materials are retained only as appendix or exploratory audit material. They are not the main claim of the restored paper version.

## Main methodology

Primary methodology file:

`<OPTIMIZATION_PROJECT_ROOT>/PREDICTIVE_LOOP_ENGINEERING_FOR_PDM.md`

This is the restored conceptual backbone. It defines the closed-loop flow:

1. Observation and context.
2. Health prediction loop.
3. Action feasibility loop.
4. Governance loop.
5. RL decision loop.
6. Environment feedback loop.
7. Evaluation loop.
8. Agent repair loop.

## Main executable surface

Use these files as the restored main code path:

- `Optimized_maintenance_2002_fullrun_latest.ipynb`
- `predictive_loop_core.py`
- `run_reproduce_current.py`
- `run_predictive_loop_smoke.py`
- `run_predictive_loop_full.py`
- `evaluate_predictive_loop.py`
- `tests\test_predictive_loop_contracts.py`

Supporting but still aligned with the restored version:

- `generate_advanced_result_figures.py`
- `build_correct_paper_figure_bundle.py`
- `implementation_gap_metrics.py`
- `external_cost_support_data.py`
- `case1_tep_cost_proxy.py`
- `case2_fleet_cost_proxy.py`
- `run_cost_proxy_sensitivity.py`

## Main result figures

The restored figure source should prioritize:

`<OPTIMIZATION_PROJECT_ROOT>`

Within that folder:

- `recreated_from_current_tables`: recreated benchmark figures from current tables.
- `comparison_sheets`: reference-vs-recreated visual checks.
- `historical_reference`: historical notebook figures copied from the approved reference figure source.
- `paper_style_gallery.png`: visual gallery of the restored figure package.
- `FIGURE_PROVENANCE.md`: figure provenance and claim boundary.

## Organized restore package

The non-destructive restore package is here:

`<OPTIMIZATION_PROJECT_ROOT>`

It contains:

- `asset_manifest.csv`: full scanned file inventory.
- `asset_manifest.json`: full scanned file inventory in JSON.
- `asset_summary.md`: scan summary.
- `duplicate_candidates.csv`: duplicate candidates for review only.
- `organized_asset_manifest.csv`: inventory of the organized restore package.
- `organized_assets`: categorized copies of methodology, code, figures, reports, and appendix material.

## Organized asset buckets

- `00_MAIN_predictive_loop_engineering`: restored main methodology, code, tables, reports, and paper-style figures.
- `01_SUPPORT_external_cost_proxy`: external cost proxy files and reports. These support interpretation and sensitivity analysis, not main training claims.
- `02_SUPPORT_tests_configs`: configs and tests for the restored scaffold.
- `90_APPENDIX_nash_not_main_claim`: Nash and exact-game files retained as appendix/exploratory audit material.
- `99_FULL_MANIFESTS`: scan manifests and duplicate-candidate reports.
- `a06_docs_all`: all scanned methodology/report documents copied with short file names.
- `a07_code_all`: all scanned code/notebook/config files copied with short file names.
- `a08_figures_all`: all scanned PNG/PDF figures copied with short file names.

The full-source mapping for these short-name folders is:

`<OPTIMIZATION_PROJECT_ROOT>/all_short_assets_source_map.csv`

## Claim boundary after restore

Safe main claims:

- The method is a predictive-loop engineering framework for predictive maintenance.
- The loop couples health prediction, feasibility constraints, governance profiles, masked RL decisions, environment feedback, and ledger-aligned evaluation.
- Case 1 and Case 2 are treated as two case studies under a unified audit scaffold.
- Figures and tables should be tied to explicit provenance labels: real historical output, recreated current table, proxy, or illustrative demo.

Claims to avoid in the restored version:

- global exact Nash as the main paper result;
- exact Nash for the original continuous simulator;
- unqualified leakage-free Case 2 generalization;
- real industrial deployment or site-level economic optimality;
- treating proxy cost sensitivity as a new main experiment.

## Practical instruction

When writing the paper from this restored version:

1. Start from `PREDICTIVE_LOOP_ENGINEERING_FOR_PDM.md`.
2. Use `predictive_loop_project_map.md` for code and evidence mapping.
3. Use `figure_manifest.md` and `FIGURE_PROVENANCE.md` before selecting figures.
4. Use Nash files only if an appendix is explicitly needed.
5. Keep the exact-Nash narrative out of the main abstract, main contribution list, and main methodology.
