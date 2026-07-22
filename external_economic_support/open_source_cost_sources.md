# Open-Source Cost Sources

This file inventories sources that are safe to cite when constructing auxiliary techno-economic proxy ledgers.

## Case 1

| Source | Type | Year | Case | Ledger terms | Use mode | Safe to cite |
| --- | --- | --- | --- | --- | --- | --- |
| A Plant-Wide Industrial Process Control Problem | peer-reviewed paper | 1993 | Case 1 | gross_operating_value, production_loss_cost, failure_shutdown_cost, hi_risk_penalty | conceptual_justification, benchmark_realism | yes |
| pyTEP: A Python package for interactive simulations of the Tennessee Eastman process | peer-reviewed paper | 2022 | Case 1 | gross_operating_value, production_loss_cost, hi_risk_penalty | benchmark_realism, conceptual_justification | yes |
| An extended Tennessee Eastman simulation dataset for fault-detection and decision support systems | peer-reviewed paper | 2021 | Case 1 | gross_operating_value, production_loss_cost, deferred_maintenance_risk_cost, hi_risk_penalty | benchmark_realism, conceptual_justification | yes |
| A Multi-Stage Economic NMPC for the Tennessee Eastman Challenge Process | peer-reviewed paper | 2020 | Case 1 | gross_operating_value, production_loss_cost, failure_shutdown_cost, net_system_value | conceptual_justification, range_calibration | yes |
| Maintenance Costs in the Process Industry: A Literature Review | peer-reviewed paper | 2019 | Case 1 | preventive_maintenance_cost, corrective_maintenance_cost, shared_crew_cost, spare_stockout_cost, deferred_maintenance_risk_cost | conceptual_justification, parameter_range | yes |
| The True Cost of Downtime 2024 | public industry report | 2024 | Case 1 | production_loss_cost, failure_shutdown_cost, spare_stockout_cost, deferred_maintenance_risk_cost | conceptual_justification, parameter_range, sensitivity_analysis_only | yes |
| Predictive Maintenance 4.0 | public industry report | 2022 | Case 1, Case 2 | deferred_maintenance_risk_cost, availability_value, implementation_gap, hi_risk_penalty | conceptual_justification, sensitivity_analysis_only | yes |
| Integrating spare part inventory management and predictive maintenance as a digital supply chain solution | peer-reviewed paper | 2025 | Case 1, Case 2 | spare_stockout_cost, logistics_coordination_cost, shared_crew_cost, deferred_maintenance_risk_cost | conceptual_justification, parameter_range | yes |

## Case 2

| Source | Type | Year | Case | Ledger terms | Use mode | Safe to cite |
| --- | --- | --- | --- | --- | --- | --- |
| Predictive Maintenance 4.0 | public industry report | 2022 | Case 1, Case 2 | deferred_maintenance_risk_cost, availability_value, implementation_gap, hi_risk_penalty | conceptual_justification, sensitivity_analysis_only | yes |
| Integrating spare part inventory management and predictive maintenance as a digital supply chain solution | peer-reviewed paper | 2025 | Case 1, Case 2 | spare_stockout_cost, logistics_coordination_cost, shared_crew_cost, deferred_maintenance_risk_cost | conceptual_justification, parameter_range | yes |
| BTS Form 41 Financial Data | government dataset | 2026 | Case 2 | preventive_maintenance_cost, corrective_maintenance_cost, scheduled_service_value, net_system_value | numerical_calibration, parameter_range | yes |
| BTS Schedule P-5.2 and P-6 Operating Expense Tables | government dataset | 2026 | Case 2 | preventive_maintenance_cost, corrective_maintenance_cost, facility_occupation_cost | numerical_calibration, parameter_range | yes |
| BTS Airline On-Time Performance Data | government dataset | 2026 | Case 2 | flight_delay_cost, cancellation_or_mission_loss, scheduled_service_value | numerical_calibration, benchmark_realism | yes |
| Economic Values for FAA Investment and Regulatory Decisions | government technical report | 2024 | Case 2 | flight_delay_cost, facility_queue_delay_cost, cancellation_or_mission_loss, net_system_value | conceptual_justification, parameter_range | yes |
| European airline delay cost reference values | technical report | 2015 | Case 2 | flight_delay_cost, facility_queue_delay_cost, cancellation_or_mission_loss | numerical_calibration, parameter_range | yes |
| Aircraft Operational Availability (2nd Edition) | technical report | 2022 | Case 2 | availability_value, scheduled_service_value, failure_cost | conceptual_justification, benchmark_realism | yes |
| A Large-Scale Annotated Multivariate Time Series Aviation Maintenance Dataset from the NGAFID | open benchmark paper | 2022 | Case 2 | hi_risk_penalty, deferred_maintenance_risk_cost | benchmark_realism, conceptual_justification | yes |
| NASA C-MAPSS Turbofan Engine Degradation Data | government dataset | 2008 | Case 2 | hi_risk_penalty | benchmark_realism | yes |
| Condition-Based Maintenance scheduling of an aircraft fleet under partial observability: A Deep Reinforcement Learning approach | peer-reviewed paper | 2024 | Case 2 | preventive_maintenance_cost, corrective_maintenance_cost, facility_occupation_cost, facility_queue_delay_cost, deferred_maintenance_risk_cost | conceptual_justification, parameter_range | yes |
| Dynamic Optimization for Airline Maintenance Operations | peer-reviewed paper | 2020 | Case 2 | failure_cost, facility_queue_delay_cost, cancellation_or_mission_loss, facility_occupation_cost | conceptual_justification, parameter_range | yes |

## Source Notes

### A Plant-Wide Industrial Process Control Problem
- URL: https://www.abo.fi/~khaggblo/RS/Downs.pdf
- Citation: Downs, J. J., & Vogel, E. F. (1993). A plant-wide industrial process control problem. Computers & Chemical Engineering, 17(3), 245-255.
- Variables: TEP process flowsheet, manipulated variables, disturbances, control benchmark setup
- Supports: gross_operating_value, production_loss_cost, failure_shutdown_cost, hi_risk_penalty
- Limitations: Not a maintenance accounting source; it supports process structure and failure context rather than plant cost books.
- Notes: Primary benchmark source for the Tennessee Eastman process used in Case 1.

### pyTEP: A Python package for interactive simulations of the Tennessee Eastman process
- URL: https://orbit.dtu.dk/en/publications/pytep-a-python-package-for-interactive-simulations-of-the-tenness/
- Citation: Reinartz, C., & Enevoldsen, T. T. (2022). pyTEP: A Python package for interactive simulations of the Tennessee Eastman process. SoftwareX, 18, 101053. https://doi.org/10.1016/j.softx.2022.101053
- Variables: Open-source TEP simulator, configurable operating conditions, stored simulation data
- Supports: gross_operating_value, production_loss_cost, hi_risk_penalty
- Limitations: Supports reproducible simulation and state evolution, not plant-specific maintenance or accounting costs.
- Notes: Useful for explaining why Case 1 can be audited with open process simulation infrastructure.

### An extended Tennessee Eastman simulation dataset for fault-detection and decision support systems
- URL: https://orbit.dtu.dk/en/publications/an-extended-tennessee-eastman-simulation-dataset-for-fault-detect/
- Citation: Reinartz, C. C., Kulahci, M., & Ravn, O. (2021). An extended Tennessee Eastman simulation dataset for fault-detection and decision support systems. Computers & Chemical Engineering, 149, 107281. https://doi.org/10.1016/j.compchemeng.2021.107281
- Variables: Fault-detection and decision-support simulation data; supplementary reference dataset
- Supports: gross_operating_value, production_loss_cost, deferred_maintenance_risk_cost, hi_risk_penalty
- Limitations: Provides benchmark data realism, but no direct plant maintenance cost ledger.
- Notes: Strengthens the claim that Case 1 uses richer open benchmark evidence than the original TEP alone.

### A Multi-Stage Economic NMPC for the Tennessee Eastman Challenge Process
- URL: https://ifatwww.et.uni-magdeburg.de/ifac2020/media/pdfs/4187.pdf
- Citation: Tatulea-Codrean, A., Fischer, J., & Engell, S. (2020). A Multi-Stage Economic NMPC for the Tennessee Eastman Challenge Process. IFAC-PapersOnLine, 53(2), 6069-6075. https://doi.org/10.1016/j.ifacol.2020.12.1678
- Variables: Profitability-oriented objective framing, plant-wide constraints, economically motivated control setup
- Supports: gross_operating_value, production_loss_cost, failure_shutdown_cost, net_system_value
- Limitations: Economic objective is controller-specific and still not a public plant accounting ledger.
- Notes: Supports the idea that Case 1 can be evaluated with explicit profitability-oriented proxy terms.

### Maintenance Costs in the Process Industry: A Literature Review
- URL: https://orbit.dtu.dk/en/publications/maintenance-costs-in-the-process-industry-a-literature-review/
- Citation: Lemes, L. C., & Hvam, L. (2019). Maintenance Costs in the Process Industry: A Literature Review. Proceedings of the IEEE International Conference on Industrial Engineering and Engineering Management (IEEM), 1481-1485. https://doi.org/10.1109/IEEM44572.2019.8978559
- Variables: Maintenance cost clusters, qualitative magnitude discussion, process-industry maintenance factors
- Supports: preventive_maintenance_cost, corrective_maintenance_cost, shared_crew_cost, spare_stockout_cost, deferred_maintenance_risk_cost
- Limitations: Review-level synthesis rather than a single benchmark with downloadable cost tables.
- Notes: Useful umbrella source for maintenance cost term taxonomy in Case 1.

### The True Cost of Downtime 2024
- URL: https://assets.new.siemens.com/siemens/assets/api/uuid%3A1b43afb5-2d07-47f7-9eb7-893fe7d0bc59/TCOD-2024_original.pdf
- Citation: Siemens. (2024). The True Cost of Downtime 2024.
- Variables: Unplanned downtime impact, savings potential of PdM, spare and shutdown burden narratives
- Supports: production_loss_cost, failure_shutdown_cost, spare_stockout_cost, deferred_maintenance_risk_cost
- Limitations: Survey-based and cross-industry; not TEP-specific and not plant-accounting-grade.
- Notes: Good for motivating downtime and spare-related proxy terms but should be framed conservatively.

### Predictive Maintenance 4.0
- URL: https://www.pwc.nl/nl/assets/documents/pwc-predictive-maintenance-4-0.pdf
- Citation: PwC. (2022). Predictive Maintenance 4.0.
- Variables: Uptime, cost reduction, lifetime extension, risk reduction, implementation constraints
- Supports: deferred_maintenance_risk_cost, availability_value, implementation_gap, hi_risk_penalty
- Limitations: Organizational value-driver source; not suitable for exact cost coefficients.
- Notes: Useful for linking predictive maintenance strategy to implementation and governance constraints.

### Integrating spare part inventory management and predictive maintenance as a digital supply chain solution
- URL: https://researchportal.northumbria.ac.uk/en/publications/integrating-spare-part-inventory-management-and-predictive-mainte/
- Citation: Shokri, A., Toliyat, S. M. H., Hu, S., & Skoumpopoulou, D. (2025). Integrating spare part inventory management and predictive maintenance as a digital supply chain solution. Journal of Modelling in Management, 20(3), 1003-1029. https://doi.org/10.1108/JM2-05-2024-0131
- Variables: Spare-part inventory logic, predictive maintenance coupling, digital supply-chain implications
- Supports: spare_stockout_cost, logistics_coordination_cost, shared_crew_cost, deferred_maintenance_risk_cost
- Limitations: Cross-domain integration paper; not specific to either TEP or airline accounting.
- Notes: Useful bridge source for stockout and coordination cost logic.

### BTS Form 41 Financial Data
- URL: https://www.transtats.bts.gov/databases.asp?Z1qr_Qr5p=N8vn6v10&Z1qr_VQ=E&f7owrp6_VQF=D
- Citation: U.S. Bureau of Transportation Statistics. Air Carrier Financial Reports (Form 41 Financial Data).
- Variables: Balance sheet, cash flow, aircraft operating expenses, operating expenses, fuel cost and consumption
- Supports: preventive_maintenance_cost, corrective_maintenance_cost, scheduled_service_value, net_system_value
- Limitations: Carrier-level financial reporting; maintenance spending is aggregated and not component-specific.
- Notes: Primary official source for airline maintenance burden and operating-cost context.

### BTS Schedule P-5.2 and P-6 Operating Expense Tables
- URL: https://www.transtats.bts.gov/Tables.asp?QO_VQ=EGI
- Citation: U.S. Bureau of Transportation Statistics. Schedule P-5.2 and P-6 operating expense tables.
- Variables: Detailed aircraft operating expenses, direct maintenance of flight equipment, total operating expenses
- Supports: preventive_maintenance_cost, corrective_maintenance_cost, facility_occupation_cost
- Limitations: Aggregated by aircraft type/carrier; no direct mapping to a single component maintenance intervention.
- Notes: Best official open source for maintenance expense rate proxies in Case 2.

### BTS Airline On-Time Performance Data
- URL: https://transtats.bts.gov/DatabaseInfo.asp?DB_URL=&QO_VQ=EFD
- Citation: U.S. Bureau of Transportation Statistics. Airline On-Time Performance Data.
- Variables: Scheduled and actual departure/arrival times, cancellations, diversions, taxi times, delay causes, air time, distance
- Supports: flight_delay_cost, cancellation_or_mission_loss, scheduled_service_value
- Limitations: Delay minutes are observed outcomes; converting them to airline cost still needs an external cost-per-minute reference.
- Notes: Primary official source for delay-minute and cancellation observables in Case 2.

### Economic Values for FAA Investment and Regulatory Decisions
- URL: https://www.faa.gov/regulations_policies/policy_guidance/benefit_cost/econ-value-toc.pdf
- Citation: Federal Aviation Administration. Economic Values for FAA Investment and Regulatory Decisions.
- Variables: Economic analysis framework, aircraft utilization factors, delay propagation treatment, regulatory decision values
- Supports: flight_delay_cost, facility_queue_delay_cost, cancellation_or_mission_loss, net_system_value
- Limitations: Framework-oriented guidance; not a direct airline maintenance price list.
- Notes: Useful for justifying post-hoc cost-of-delay treatment and propagation sensitivity.

### European airline delay cost reference values
- URL: https://www.eurocontrol.int/publication/european-airline-delay-cost-reference-values
- Citation: Cook, A., & Tanner, G. (2015). European airline delay cost reference values. EUROCONTROL / University of Westminster.
- Variables: Delay cost reference values by delay type and aircraft category
- Supports: flight_delay_cost, facility_queue_delay_cost, cancellation_or_mission_loss
- Limitations: European reference values; regional and fleet-composition differences remain.
- Notes: Best open reference for cost-per-minute delay sensitivity in Case 2.

### Aircraft Operational Availability (2nd Edition)
- URL: https://www.iata.org/contentassets/bf8ca67c8bcd4358b3d004b0d6d0916f/aoa-2nded-2022.pdf
- Citation: IATA. (2022). Aircraft Operational Availability (2nd Edition).
- Variables: Operational availability definitions, planned/unplanned grounding categories, KPI guidance
- Supports: availability_value, scheduled_service_value, failure_cost
- Limitations: Defines availability and grounding concepts, but not airline-specific revenue conversion.
- Notes: Good source for keeping Case 2 availability accounting operational rather than ad hoc.

### A Large-Scale Annotated Multivariate Time Series Aviation Maintenance Dataset from the NGAFID
- URL: https://arxiv.org/abs/2210.07317
- Citation: Yang, H., & Desell, T. (2022). A Large-Scale Annotated Multivariate Time Series Aviation Maintenance Dataset from the NGAFID. arXiv:2210.07317. https://doi.org/10.48550/arXiv.2210.07317
- Variables: Flight records, maintenance events, before/after maintenance labels, RUL framing
- Supports: hi_risk_penalty, deferred_maintenance_risk_cost
- Limitations: Real maintenance benchmark for health modeling, but not an airline cost ledger.
- Notes: Supports the health and maintenance realism of Case 2 while remaining clearly separate from economic calibration.

### NASA C-MAPSS Turbofan Engine Degradation Data
- URL: https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/
- Citation: Saxena, A., & Goebel, K. (2008). Turbofan Engine Degradation Simulation Data Set. NASA Prognostics Data Repository.
- Variables: Run-to-failure sensor trajectories, train/test splits, RUL challenge setup
- Supports: hi_risk_penalty
- Limitations: Simulated degradation data only; should not be used as airline operating-cost evidence.
- Notes: Health-degradation support only. Keep separated from airline economics in the paper.

### Condition-Based Maintenance scheduling of an aircraft fleet under partial observability: A Deep Reinforcement Learning approach
- URL: https://research.tudelft.nl/en/publications/condition-based-maintenance-scheduling-of-an-aircraft-fleet-under-2/
- Citation: Tseremoglou, I., & Santos, B. F. (2024). Condition-Based Maintenance scheduling of an aircraft fleet under partial observability: A Deep Reinforcement Learning approach. Reliability Engineering and System Safety, 241, 109582. https://doi.org/10.1016/j.ress.2023.109582
- Variables: Maintenance resource constraints, rolling-horizon scheduling, cost reduction against corrective baseline
- Supports: preventive_maintenance_cost, corrective_maintenance_cost, facility_occupation_cost, facility_queue_delay_cost, deferred_maintenance_risk_cost
- Limitations: Case-study-specific and not an open airline accounting table, although stronger than a generic white paper.
- Notes: Useful for justifying resource-constrained fleet maintenance cost logic.

### Dynamic Optimization for Airline Maintenance Operations
- URL: https://www.ing.uc.cl/publicaciones/dynamic-optimization-for-airline-maintenance-operations/
- Citation: Lagos, C., Delgado, F., & Klapp, M. A. (2020). Dynamic Optimization for Airline Maintenance Operations. Transportation Science, 54(4), 998-1015. https://doi.org/10.1287/trsc.2020.0984
- Variables: Expired maintenance task costs, maintenance base capacity constraints, resource sharing, cancellation and delay interaction
- Supports: failure_cost, facility_queue_delay_cost, cancellation_or_mission_loss, facility_occupation_cost
- Limitations: Optimization case study rather than public carrier cost data.
- Notes: Strong source for the implementation-gap and resource-congestion logic in Case 2.
