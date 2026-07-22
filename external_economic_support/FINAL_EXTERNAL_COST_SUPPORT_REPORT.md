# Final External Cost Support Report

        ## 1. Backup

        - Latest strict backup before this stage: `<OPTIMIZATION_PROJECT_ROOT>`
        - Backup metadata complete: `true`

        ## 2. Sources discovered

        - Total selected sources: 18
        - Government datasets / technical reports: 5
        - Peer-reviewed sources: 8
        - Open benchmark or benchmark-paper sources: 5

        ## 3. Source quality matrix

        - File: `external_economic_support/source_quality_matrix.csv`
        - File: `external_economic_support/source_to_ledger_mapping.csv`

        ## 4. Case 1 cost proxy summary

        - Uses normalized production value, downtime burden, preventive/corrective maintenance burden, spare stockout burden, and HI-linked risk proxies.
        - Strongest external supports: TEP benchmark realism, TEP economic NMPC framing, process-industry maintenance cost review, public downtime reports.

        ## 5. Case 2 cost proxy summary

        - Uses public airline maintenance-expense structure, public delay-minute references, availability definitions, and fleet scheduling literature.
        - Strongest external supports: BTS Form 41 / P-5.2 / P-6, BTS on-time data, EUROCONTROL delay-cost references, IATA operational availability definitions.

        ## 6. Ledger terms supported by strong evidence

        - corrective_maintenance_cost
- flight_delay_cost
- preventive_maintenance_cost
- production_loss_cost

        ## 7. Ledger terms supported only by conceptual or weak evidence

        - availability_value
- cancellation_or_mission_loss
- deferred_maintenance_risk_cost
- facility_occupation_cost
- facility_queue_delay_cost
- failure_cost
- failure_shutdown_cost
- gross_operating_value
- hi_risk_penalty
- logistics_coordination_cost
- net_system_value
- scheduled_service_value
- shared_crew_cost
- spare_stockout_cost

        ## 8. Metrics implemented

        - Cost proxies for Case 1 and Case 2.
        - Implementation-gap metrics.
        - Sensitivity scenario runner with explicit illustrative fallback when no fresh step-wise trajectories exist.

        ## 9. Sensitivity scenarios implemented

        - `baseline_normalized`
        - `cost_saving`
        - `safety_first`
        - `availability_first`
        - `disruption_mode`

        ## 10. Generated paper tables

        - `external_economic_support/paper_table_open_source_cost_support.tex`
        - `external_economic_support/paper_table_cost_proxy_terms.tex`

        ## 11. Suggested paper claims

        - The framework supports a transparent post-hoc techno-economic proxy ledger even when proprietary cost books are unavailable.
        - The external proxy layer preserves auditability and sensitivity analysis without overwriting the original RL reward.
        - Case 2 delay and maintenance burden can be partially anchored to public operating-expense and delay references.

        ## 12. Claims that must be weakened

        - Do not claim site-specific economic optimization.
        - Do not claim airline-specific maintenance accounting precision.
        - Do not treat NGAFID or C-MAPSS as direct airline cost evidence.

        ## 13. Next steps if real industrial data become available

        1. Replace normalized proxy coefficients with enterprise-specific maintenance, labor, spare, downtime, and service-loss values.
        2. Re-run post-hoc proxy evaluation on fresh trajectory exports.
        3. If desired, perform a separate controlled experiment with `training_reward_experimental`, while preserving the original reward path.

        ## 14. Latest sensitivity files

        - Case 1 rows generated: 20
        - Case 2 rows generated: 20
        - These outputs are explicitly labeled as `illustrative_proxy_test_not_main_result` unless fresh evaluation trajectories become available.
