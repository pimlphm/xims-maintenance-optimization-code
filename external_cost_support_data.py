from __future__ import annotations

import csv
import json
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


ROOT_DIR = Path(__file__).resolve().parent
SUPPORT_DIR = ROOT_DIR / "external_economic_support"


@dataclass(frozen=True)
class SourceRecord:
    key: str
    source_name: str
    url: str
    citation: str
    source_type: str
    year: str
    coverage_period: str
    variables_available: str
    case_support: tuple[str, ...]
    ledger_support: tuple[str, ...]
    support_modes: tuple[str, ...]
    strength: str
    limitations: str
    safe_to_cite: bool
    notes: str


SOURCE_RECORDS: tuple[SourceRecord, ...] = (
    SourceRecord(
        key="downs_vogel_1993",
        source_name="A Plant-Wide Industrial Process Control Problem",
        url="https://www.abo.fi/~khaggblo/RS/Downs.pdf",
        citation="Downs, J. J., & Vogel, E. F. (1993). A plant-wide industrial process control problem. Computers & Chemical Engineering, 17(3), 245-255.",
        source_type="peer-reviewed paper",
        year="1993",
        coverage_period="Benchmark process description",
        variables_available="TEP process flowsheet, manipulated variables, disturbances, control benchmark setup",
        case_support=("Case 1",),
        ledger_support=("gross_operating_value", "production_loss_cost", "failure_shutdown_cost", "hi_risk_penalty"),
        support_modes=("conceptual_justification", "benchmark_realism"),
        strength="benchmark_realism",
        limitations="Not a maintenance accounting source; it supports process structure and failure context rather than plant cost books.",
        safe_to_cite=True,
        notes="Primary benchmark source for the Tennessee Eastman process used in Case 1.",
    ),
    SourceRecord(
        key="reinartz_enevoldsen_2022_pytep",
        source_name="pyTEP: A Python package for interactive simulations of the Tennessee Eastman process",
        url="https://orbit.dtu.dk/en/publications/pytep-a-python-package-for-interactive-simulations-of-the-tenness/",
        citation="Reinartz, C., & Enevoldsen, T. T. (2022). pyTEP: A Python package for interactive simulations of the Tennessee Eastman process. SoftwareX, 18, 101053. https://doi.org/10.1016/j.softx.2022.101053",
        source_type="peer-reviewed paper",
        year="2022",
        coverage_period="Open-source simulator paper",
        variables_available="Open-source TEP simulator, configurable operating conditions, stored simulation data",
        case_support=("Case 1",),
        ledger_support=("gross_operating_value", "production_loss_cost", "hi_risk_penalty"),
        support_modes=("benchmark_realism", "conceptual_justification"),
        strength="benchmark_realism",
        limitations="Supports reproducible simulation and state evolution, not plant-specific maintenance or accounting costs.",
        safe_to_cite=True,
        notes="Useful for explaining why Case 1 can be audited with open process simulation infrastructure.",
    ),
    SourceRecord(
        key="reinartz_kulahci_ravn_2021_extended_tep",
        source_name="An extended Tennessee Eastman simulation dataset for fault-detection and decision support systems",
        url="https://orbit.dtu.dk/en/publications/an-extended-tennessee-eastman-simulation-dataset-for-fault-detect/",
        citation="Reinartz, C. C., Kulahci, M., & Ravn, O. (2021). An extended Tennessee Eastman simulation dataset for fault-detection and decision support systems. Computers & Chemical Engineering, 149, 107281. https://doi.org/10.1016/j.compchemeng.2021.107281",
        source_type="peer-reviewed paper",
        year="2021",
        coverage_period="Extended TEP simulation dataset",
        variables_available="Fault-detection and decision-support simulation data; supplementary reference dataset",
        case_support=("Case 1",),
        ledger_support=("gross_operating_value", "production_loss_cost", "deferred_maintenance_risk_cost", "hi_risk_penalty"),
        support_modes=("benchmark_realism", "conceptual_justification"),
        strength="benchmark_realism",
        limitations="Provides benchmark data realism, but no direct plant maintenance cost ledger.",
        safe_to_cite=True,
        notes="Strengthens the claim that Case 1 uses richer open benchmark evidence than the original TEP alone.",
    ),
    SourceRecord(
        key="tatulea_codrean_2020_tep_economic_nmpc",
        source_name="A Multi-Stage Economic NMPC for the Tennessee Eastman Challenge Process",
        url="https://ifatwww.et.uni-magdeburg.de/ifac2020/media/pdfs/4187.pdf",
        citation="Tatulea-Codrean, A., Fischer, J., & Engell, S. (2020). A Multi-Stage Economic NMPC for the Tennessee Eastman Challenge Process. IFAC-PapersOnLine, 53(2), 6069-6075. https://doi.org/10.1016/j.ifacol.2020.12.1678",
        source_type="peer-reviewed paper",
        year="2020",
        coverage_period="Economically motivated TEP control study",
        variables_available="Profitability-oriented objective framing, plant-wide constraints, economically motivated control setup",
        case_support=("Case 1",),
        ledger_support=("gross_operating_value", "production_loss_cost", "failure_shutdown_cost", "net_system_value"),
        support_modes=("conceptual_justification", "range_calibration"),
        strength="conceptual_support",
        limitations="Economic objective is controller-specific and still not a public plant accounting ledger.",
        safe_to_cite=True,
        notes="Supports the idea that Case 1 can be evaluated with explicit profitability-oriented proxy terms.",
    ),
    SourceRecord(
        key="lemes_hvam_2019_process_maintenance_costs",
        source_name="Maintenance Costs in the Process Industry: A Literature Review",
        url="https://orbit.dtu.dk/en/publications/maintenance-costs-in-the-process-industry-a-literature-review/",
        citation="Lemes, L. C., & Hvam, L. (2019). Maintenance Costs in the Process Industry: A Literature Review. Proceedings of the IEEE International Conference on Industrial Engineering and Engineering Management (IEEM), 1481-1485. https://doi.org/10.1109/IEEM44572.2019.8978559",
        source_type="peer-reviewed paper",
        year="2019",
        coverage_period="Process-industry maintenance cost review",
        variables_available="Maintenance cost clusters, qualitative magnitude discussion, process-industry maintenance factors",
        case_support=("Case 1",),
        ledger_support=("preventive_maintenance_cost", "corrective_maintenance_cost", "shared_crew_cost", "spare_stockout_cost", "deferred_maintenance_risk_cost"),
        support_modes=("conceptual_justification", "parameter_range"),
        strength="range_calibration",
        limitations="Review-level synthesis rather than a single benchmark with downloadable cost tables.",
        safe_to_cite=True,
        notes="Useful umbrella source for maintenance cost term taxonomy in Case 1.",
    ),
    SourceRecord(
        key="siemens_2024_true_cost_of_downtime",
        source_name="The True Cost of Downtime 2024",
        url="https://assets.new.siemens.com/siemens/assets/api/uuid%3A1b43afb5-2d07-47f7-9eb7-893fe7d0bc59/TCOD-2024_original.pdf",
        citation="Siemens. (2024). The True Cost of Downtime 2024.",
        source_type="public industry report",
        year="2024",
        coverage_period="Five-year survey-based manufacturing and industrial downtime report",
        variables_available="Unplanned downtime impact, savings potential of PdM, spare and shutdown burden narratives",
        case_support=("Case 1",),
        ledger_support=("production_loss_cost", "failure_shutdown_cost", "spare_stockout_cost", "deferred_maintenance_risk_cost"),
        support_modes=("conceptual_justification", "parameter_range", "sensitivity_analysis_only"),
        strength="range_calibration",
        limitations="Survey-based and cross-industry; not TEP-specific and not plant-accounting-grade.",
        safe_to_cite=True,
        notes="Good for motivating downtime and spare-related proxy terms but should be framed conservatively.",
    ),
    SourceRecord(
        key="pwc_predictive_maintenance_4_0",
        source_name="Predictive Maintenance 4.0",
        url="https://www.pwc.nl/nl/assets/documents/pwc-predictive-maintenance-4-0.pdf",
        citation="PwC. (2022). Predictive Maintenance 4.0.",
        source_type="public industry report",
        year="2022",
        coverage_period="Industry survey and implementation framework",
        variables_available="Uptime, cost reduction, lifetime extension, risk reduction, implementation constraints",
        case_support=("Case 1", "Case 2"),
        ledger_support=("deferred_maintenance_risk_cost", "availability_value", "implementation_gap", "hi_risk_penalty"),
        support_modes=("conceptual_justification", "sensitivity_analysis_only"),
        strength="conceptual_support",
        limitations="Organizational value-driver source; not suitable for exact cost coefficients.",
        safe_to_cite=True,
        notes="Useful for linking predictive maintenance strategy to implementation and governance constraints.",
    ),
    SourceRecord(
        key="shokri_2025_spares_pdm",
        source_name="Integrating spare part inventory management and predictive maintenance as a digital supply chain solution",
        url="https://researchportal.northumbria.ac.uk/en/publications/integrating-spare-part-inventory-management-and-predictive-mainte/",
        citation="Shokri, A., Toliyat, S. M. H., Hu, S., & Skoumpopoulou, D. (2025). Integrating spare part inventory management and predictive maintenance as a digital supply chain solution. Journal of Modelling in Management, 20(3), 1003-1029. https://doi.org/10.1108/JM2-05-2024-0131",
        source_type="peer-reviewed paper",
        year="2025",
        coverage_period="Digital supply-chain integration study",
        variables_available="Spare-part inventory logic, predictive maintenance coupling, digital supply-chain implications",
        case_support=("Case 1", "Case 2"),
        ledger_support=("spare_stockout_cost", "logistics_coordination_cost", "shared_crew_cost", "deferred_maintenance_risk_cost"),
        support_modes=("conceptual_justification", "parameter_range"),
        strength="conceptual_support",
        limitations="Cross-domain integration paper; not specific to either TEP or airline accounting.",
        safe_to_cite=True,
        notes="Useful bridge source for stockout and coordination cost logic.",
    ),
    SourceRecord(
        key="bts_form41_overview",
        source_name="BTS Form 41 Financial Data",
        url="https://www.transtats.bts.gov/databases.asp?Z1qr_Qr5p=N8vn6v10&Z1qr_VQ=E&f7owrp6_VQF=D",
        citation="U.S. Bureau of Transportation Statistics. Air Carrier Financial Reports (Form 41 Financial Data).",
        source_type="government dataset",
        year="2026",
        coverage_period="Ongoing quarterly reporting",
        variables_available="Balance sheet, cash flow, aircraft operating expenses, operating expenses, fuel cost and consumption",
        case_support=("Case 2",),
        ledger_support=("preventive_maintenance_cost", "corrective_maintenance_cost", "scheduled_service_value", "net_system_value"),
        support_modes=("numerical_calibration", "parameter_range"),
        strength="strong_numeric",
        limitations="Carrier-level financial reporting; maintenance spending is aggregated and not component-specific.",
        safe_to_cite=True,
        notes="Primary official source for airline maintenance burden and operating-cost context.",
    ),
    SourceRecord(
        key="bts_schedule_p52_p6",
        source_name="BTS Schedule P-5.2 and P-6 Operating Expense Tables",
        url="https://www.transtats.bts.gov/Tables.asp?QO_VQ=EGI",
        citation="U.S. Bureau of Transportation Statistics. Schedule P-5.2 and P-6 operating expense tables.",
        source_type="government dataset",
        year="2026",
        coverage_period="Quarterly",
        variables_available="Detailed aircraft operating expenses, direct maintenance of flight equipment, total operating expenses",
        case_support=("Case 2",),
        ledger_support=("preventive_maintenance_cost", "corrective_maintenance_cost", "facility_occupation_cost"),
        support_modes=("numerical_calibration", "parameter_range"),
        strength="strong_numeric",
        limitations="Aggregated by aircraft type/carrier; no direct mapping to a single component maintenance intervention.",
        safe_to_cite=True,
        notes="Best official open source for maintenance expense rate proxies in Case 2.",
    ),
    SourceRecord(
        key="bts_ontime",
        source_name="BTS Airline On-Time Performance Data",
        url="https://transtats.bts.gov/DatabaseInfo.asp?DB_URL=&QO_VQ=EFD",
        citation="U.S. Bureau of Transportation Statistics. Airline On-Time Performance Data.",
        source_type="government dataset",
        year="2026",
        coverage_period="1987-2026 monthly",
        variables_available="Scheduled and actual departure/arrival times, cancellations, diversions, taxi times, delay causes, air time, distance",
        case_support=("Case 2",),
        ledger_support=("flight_delay_cost", "cancellation_or_mission_loss", "scheduled_service_value"),
        support_modes=("numerical_calibration", "benchmark_realism"),
        strength="strong_numeric",
        limitations="Delay minutes are observed outcomes; converting them to airline cost still needs an external cost-per-minute reference.",
        safe_to_cite=True,
        notes="Primary official source for delay-minute and cancellation observables in Case 2.",
    ),
    SourceRecord(
        key="faa_economic_values",
        source_name="Economic Values for FAA Investment and Regulatory Decisions",
        url="https://www.faa.gov/regulations_policies/policy_guidance/benefit_cost/econ-value-toc.pdf",
        citation="Federal Aviation Administration. Economic Values for FAA Investment and Regulatory Decisions.",
        source_type="government technical report",
        year="2024",
        coverage_period="Current FAA benefit-cost guidance",
        variables_available="Economic analysis framework, aircraft utilization factors, delay propagation treatment, regulatory decision values",
        case_support=("Case 2",),
        ledger_support=("flight_delay_cost", "facility_queue_delay_cost", "cancellation_or_mission_loss", "net_system_value"),
        support_modes=("conceptual_justification", "parameter_range"),
        strength="range_calibration",
        limitations="Framework-oriented guidance; not a direct airline maintenance price list.",
        safe_to_cite=True,
        notes="Useful for justifying post-hoc cost-of-delay treatment and propagation sensitivity.",
    ),
    SourceRecord(
        key="eurocontrol_delay_values",
        source_name="European airline delay cost reference values",
        url="https://www.eurocontrol.int/publication/european-airline-delay-cost-reference-values",
        citation="Cook, A., & Tanner, G. (2015). European airline delay cost reference values. EUROCONTROL / University of Westminster.",
        source_type="technical report",
        year="2015",
        coverage_period="Reference year 2014",
        variables_available="Delay cost reference values by delay type and aircraft category",
        case_support=("Case 2",),
        ledger_support=("flight_delay_cost", "facility_queue_delay_cost", "cancellation_or_mission_loss"),
        support_modes=("numerical_calibration", "parameter_range"),
        strength="strong_numeric",
        limitations="European reference values; regional and fleet-composition differences remain.",
        safe_to_cite=True,
        notes="Best open reference for cost-per-minute delay sensitivity in Case 2.",
    ),
    SourceRecord(
        key="iata_aircraft_operational_availability",
        source_name="Aircraft Operational Availability (2nd Edition)",
        url="https://www.iata.org/contentassets/bf8ca67c8bcd4358b3d004b0d6d0916f/aoa-2nded-2022.pdf",
        citation="IATA. (2022). Aircraft Operational Availability (2nd Edition).",
        source_type="technical report",
        year="2022",
        coverage_period="Industry operational availability definitions",
        variables_available="Operational availability definitions, planned/unplanned grounding categories, KPI guidance",
        case_support=("Case 2",),
        ledger_support=("availability_value", "scheduled_service_value", "failure_cost"),
        support_modes=("conceptual_justification", "benchmark_realism"),
        strength="conceptual_support",
        limitations="Defines availability and grounding concepts, but not airline-specific revenue conversion.",
        safe_to_cite=True,
        notes="Good source for keeping Case 2 availability accounting operational rather than ad hoc.",
    ),
    SourceRecord(
        key="ngafid_dataset_paper",
        source_name="A Large-Scale Annotated Multivariate Time Series Aviation Maintenance Dataset from the NGAFID",
        url="https://arxiv.org/abs/2210.07317",
        citation="Yang, H., & Desell, T. (2022). A Large-Scale Annotated Multivariate Time Series Aviation Maintenance Dataset from the NGAFID. arXiv:2210.07317. https://doi.org/10.48550/arXiv.2210.07317",
        source_type="open benchmark paper",
        year="2022",
        coverage_period="31,177 flight hours across 28,935 flights and 2,111 maintenance events",
        variables_available="Flight records, maintenance events, before/after maintenance labels, RUL framing",
        case_support=("Case 2",),
        ledger_support=("hi_risk_penalty", "deferred_maintenance_risk_cost"),
        support_modes=("benchmark_realism", "conceptual_justification"),
        strength="benchmark_realism",
        limitations="Real maintenance benchmark for health modeling, but not an airline cost ledger.",
        safe_to_cite=True,
        notes="Supports the health and maintenance realism of Case 2 while remaining clearly separate from economic calibration.",
    ),
    SourceRecord(
        key="nasa_cmapss",
        source_name="NASA C-MAPSS Turbofan Engine Degradation Data",
        url="https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/",
        citation="Saxena, A., & Goebel, K. (2008). Turbofan Engine Degradation Simulation Data Set. NASA Prognostics Data Repository.",
        source_type="government dataset",
        year="2008",
        coverage_period="Four simulated degradation subsets",
        variables_available="Run-to-failure sensor trajectories, train/test splits, RUL challenge setup",
        case_support=("Case 2",),
        ledger_support=("hi_risk_penalty",),
        support_modes=("benchmark_realism",),
        strength="benchmark_realism",
        limitations="Simulated degradation data only; should not be used as airline operating-cost evidence.",
        safe_to_cite=True,
        notes="Health-degradation support only. Keep separated from airline economics in the paper.",
    ),
    SourceRecord(
        key="tseremoglou_santos_2024",
        source_name="Condition-Based Maintenance scheduling of an aircraft fleet under partial observability: A Deep Reinforcement Learning approach",
        url="https://research.tudelft.nl/en/publications/condition-based-maintenance-scheduling-of-an-aircraft-fleet-under-2/",
        citation="Tseremoglou, I., & Santos, B. F. (2024). Condition-Based Maintenance scheduling of an aircraft fleet under partial observability: A Deep Reinforcement Learning approach. Reliability Engineering and System Safety, 241, 109582. https://doi.org/10.1016/j.ress.2023.109582",
        source_type="peer-reviewed paper",
        year="2024",
        coverage_period="Large-airline case study",
        variables_available="Maintenance resource constraints, rolling-horizon scheduling, cost reduction against corrective baseline",
        case_support=("Case 2",),
        ledger_support=("preventive_maintenance_cost", "corrective_maintenance_cost", "facility_occupation_cost", "facility_queue_delay_cost", "deferred_maintenance_risk_cost"),
        support_modes=("conceptual_justification", "parameter_range"),
        strength="conceptual_support",
        limitations="Case-study-specific and not an open airline accounting table, although stronger than a generic white paper.",
        safe_to_cite=True,
        notes="Useful for justifying resource-constrained fleet maintenance cost logic.",
    ),
    SourceRecord(
        key="lagos_delgado_klapp_2020",
        source_name="Dynamic Optimization for Airline Maintenance Operations",
        url="https://www.ing.uc.cl/publicaciones/dynamic-optimization-for-airline-maintenance-operations/",
        citation="Lagos, C., Delgado, F., & Klapp, M. A. (2020). Dynamic Optimization for Airline Maintenance Operations. Transportation Science, 54(4), 998-1015. https://doi.org/10.1287/trsc.2020.0984",
        source_type="peer-reviewed paper",
        year="2020",
        coverage_period="Airline maintenance scheduling optimization study",
        variables_available="Expired maintenance task costs, maintenance base capacity constraints, resource sharing, cancellation and delay interaction",
        case_support=("Case 2",),
        ledger_support=("failure_cost", "facility_queue_delay_cost", "cancellation_or_mission_loss", "facility_occupation_cost"),
        support_modes=("conceptual_justification", "parameter_range"),
        strength="conceptual_support",
        limitations="Optimization case study rather than public carrier cost data.",
        safe_to_cite=True,
        notes="Strong source for the implementation-gap and resource-congestion logic in Case 2.",
    ),
)


LEDGER_MAPPING_ROWS: tuple[dict[str, str], ...] = (
    {
        "case": "Case 1",
        "ledger_term": "gross_operating_value",
        "source_name": "A Multi-Stage Economic NMPC for the Tennessee Eastman Challenge Process",
        "source_type": "peer-reviewed paper",
        "usable_variable": "Plant profitability / economically motivated objective",
        "how_used": "Motivates positive value for sustained profitable production under TEP-like constraints.",
        "strength_of_support": "conceptual_support",
        "limitation": "Not a maintenance accounting ledger.",
        "paper_sentence": "Case 1 gross operating value is treated as a normalized production-profit proxy rather than a plant-specific accounting line.",
    },
    {
        "case": "Case 1",
        "ledger_term": "production_loss_cost",
        "source_name": "The True Cost of Downtime 2024",
        "source_type": "public industry report",
        "usable_variable": "Unplanned downtime burden",
        "how_used": "Supports modeling downtime-induced production loss as an economically material term.",
        "strength_of_support": "range_calibration",
        "limitation": "Survey-based and cross-industry.",
        "paper_sentence": "Production loss cost is evaluated through normalized downtime proxies informed by public downtime studies.",
    },
    {
        "case": "Case 1",
        "ledger_term": "preventive_maintenance_cost",
        "source_name": "Maintenance Costs in the Process Industry: A Literature Review",
        "source_type": "peer-reviewed paper",
        "usable_variable": "Process-industry maintenance cost clusters",
        "how_used": "Supports separating planned maintenance burden from failure-related cost.",
        "strength_of_support": "range_calibration",
        "limitation": "Review-level source; no single plant ledger.",
        "paper_sentence": "Preventive maintenance cost is represented as a configurable proxy term drawn from process-industry maintenance cost categories.",
    },
    {
        "case": "Case 1",
        "ledger_term": "corrective_maintenance_cost",
        "source_name": "Maintenance Costs in the Process Industry: A Literature Review",
        "source_type": "peer-reviewed paper",
        "usable_variable": "Corrective/reactive maintenance categories",
        "how_used": "Supports higher burden for emergency and failure-driven interventions.",
        "strength_of_support": "range_calibration",
        "limitation": "Not benchmark-specific.",
        "paper_sentence": "Corrective maintenance cost remains distinct from preventive cost and escalates under emergency intervention logic.",
    },
    {
        "case": "Case 1",
        "ledger_term": "failure_shutdown_cost",
        "source_name": "The True Cost of Downtime 2024",
        "source_type": "public industry report",
        "usable_variable": "Shutdown and unplanned downtime impact",
        "how_used": "Justifies large shutdown penalties when failure forces production stoppage.",
        "strength_of_support": "conceptual_support",
        "limitation": "Not process-benchmark-specific.",
        "paper_sentence": "Failure shutdown cost captures the disproportionate burden of late intervention and forced line stops.",
    },
    {
        "case": "Case 1",
        "ledger_term": "logistics_coordination_cost",
        "source_name": "Integrating spare part inventory management and predictive maintenance as a digital supply chain solution",
        "source_type": "peer-reviewed paper",
        "usable_variable": "Spare-part and digital supply-chain coupling",
        "how_used": "Motivates coordination burden when multiple plants compete for shared resources.",
        "strength_of_support": "conceptual_support",
        "limitation": "Cross-domain supply-chain source.",
        "paper_sentence": "Logistics coordination cost proxies the extra overhead created by multi-plant maintenance concurrency.",
    },
    {
        "case": "Case 1",
        "ledger_term": "shared_crew_cost",
        "source_name": "Maintenance Costs in the Process Industry: A Literature Review",
        "source_type": "peer-reviewed paper",
        "usable_variable": "Labor-related maintenance cost factors",
        "how_used": "Supports explicit crew-related burden under simultaneous maintenance.",
        "strength_of_support": "conceptual_support",
        "limitation": "No benchmark-specific labor tariff.",
        "paper_sentence": "Shared crew cost is modeled as a normalized coordination burden rather than a wage-sheet estimate.",
    },
    {
        "case": "Case 1",
        "ledger_term": "spare_stockout_cost",
        "source_name": "Integrating spare part inventory management and predictive maintenance as a digital supply chain solution",
        "source_type": "peer-reviewed paper",
        "usable_variable": "Spare-part inventory / predictive maintenance coupling",
        "how_used": "Supports explicit stockout and spare-shortage penalties.",
        "strength_of_support": "conceptual_support",
        "limitation": "Not TEP-specific.",
        "paper_sentence": "Spare stockout cost keeps inventory infeasibility visible in the maintenance decision ledger.",
    },
    {
        "case": "Case 1",
        "ledger_term": "deferred_maintenance_risk_cost",
        "source_name": "Predictive Maintenance 4.0",
        "source_type": "public industry report",
        "usable_variable": "Risk-reduction and uptime value drivers",
        "how_used": "Supports representing the economic burden of postponing needed maintenance.",
        "strength_of_support": "conceptual_support",
        "limitation": "Implementation/value-driver report, not a process-plant cost sheet.",
        "paper_sentence": "Deferred maintenance risk cost is an evidence-supported proxy for the economic consequence of postponing intervention.",
    },
    {
        "case": "Case 1",
        "ledger_term": "hi_risk_penalty",
        "source_name": "A Plant-Wide Industrial Process Control Problem",
        "source_type": "peer-reviewed paper",
        "usable_variable": "Failure-prone benchmark operating context",
        "how_used": "Supports a safety-margin proxy when HI approaches failure regions.",
        "strength_of_support": "weak_support",
        "limitation": "No direct HI-price mapping in the benchmark.",
        "paper_sentence": "HI risk penalty is a transparent safety proxy, not a directly observed accounting cost.",
    },
    {
        "case": "Case 1",
        "ledger_term": "net_system_value",
        "source_name": "A Multi-Stage Economic NMPC for the Tennessee Eastman Challenge Process",
        "source_type": "peer-reviewed paper",
        "usable_variable": "Economically motivated objective under process constraints",
        "how_used": "Supports aggregating value and cost terms into a single interpretable system-value proxy.",
        "strength_of_support": "conceptual_support",
        "limitation": "Aggregation remains proxy-based.",
        "paper_sentence": "Net system value aggregates normalized operating value and explicit maintenance burdens for post-hoc policy comparison.",
    },
    {
        "case": "Case 2",
        "ledger_term": "availability_value",
        "source_name": "Aircraft Operational Availability (2nd Edition)",
        "source_type": "technical report",
        "usable_variable": "Operational availability / grounding definitions",
        "how_used": "Supports valuing available aircraft and penalizing technical grounding.",
        "strength_of_support": "conceptual_support",
        "limitation": "Defines availability, not direct revenue per aircraft.",
        "paper_sentence": "Availability value is derived from open operational-availability concepts rather than proprietary revenue management data.",
    },
    {
        "case": "Case 2",
        "ledger_term": "scheduled_service_value",
        "source_name": "BTS Airline On-Time Performance Data",
        "source_type": "government dataset",
        "usable_variable": "Completed flights, schedule adherence, cancellations",
        "how_used": "Supports a service-delivery proxy linked to kept schedules and reduced cancellations.",
        "strength_of_support": "benchmark_realism",
        "limitation": "Needs external value conversion for money-like scoring.",
        "paper_sentence": "Scheduled service value rewards keeping aircraft available to protect planned service delivery.",
    },
    {
        "case": "Case 2",
        "ledger_term": "preventive_maintenance_cost",
        "source_name": "BTS Schedule P-5.2 and P-6 Operating Expense Tables",
        "source_type": "government dataset",
        "usable_variable": "Direct maintenance of flight equipment / operating expenses",
        "how_used": "Provides public maintenance-expense structure for preventive maintenance burden proxies.",
        "strength_of_support": "strong_numeric",
        "limitation": "Aggregated at carrier/aircraft-type level.",
        "paper_sentence": "Preventive maintenance cost uses public airline maintenance expense structure as an external proxy anchor.",
    },
    {
        "case": "Case 2",
        "ledger_term": "corrective_maintenance_cost",
        "source_name": "BTS Form 41 Financial Data",
        "source_type": "government dataset",
        "usable_variable": "Air carrier maintenance and operating expense aggregates",
        "how_used": "Supports higher corrective maintenance burden relative to routine scheduled action.",
        "strength_of_support": "range_calibration",
        "limitation": "No component-resolution breakdown.",
        "paper_sentence": "Corrective maintenance cost remains a configurable proxy informed by public airline maintenance cost structure.",
    },
    {
        "case": "Case 2",
        "ledger_term": "failure_cost",
        "source_name": "Dynamic Optimization for Airline Maintenance Operations",
        "source_type": "peer-reviewed paper",
        "usable_variable": "Expired maintenance task cost / cancelled flight implications",
        "how_used": "Supports escalating failure-driven cost when maintenance expires or aircraft becomes inoperative.",
        "strength_of_support": "conceptual_support",
        "limitation": "Optimization-study framing, not an accounting ledger.",
        "paper_sentence": "Failure cost represents the operational and maintenance burden of letting the asset health state deteriorate too far.",
    },
    {
        "case": "Case 2",
        "ledger_term": "facility_occupation_cost",
        "source_name": "Condition-Based Maintenance scheduling of an aircraft fleet under partial observability: A Deep Reinforcement Learning approach",
        "source_type": "peer-reviewed paper",
        "usable_variable": "Maintenance resource constraints and schedule occupation",
        "how_used": "Supports charging maintenance duration against scarce facility resources.",
        "strength_of_support": "conceptual_support",
        "limitation": "Airline case study rather than open resource price sheet.",
        "paper_sentence": "Facility occupation cost makes scarce hangar and technician time explicit in the Case 2 ledger.",
    },
    {
        "case": "Case 2",
        "ledger_term": "facility_queue_delay_cost",
        "source_name": "Condition-Based Maintenance scheduling of an aircraft fleet under partial observability: A Deep Reinforcement Learning approach",
        "source_type": "peer-reviewed paper",
        "usable_variable": "Resource-constrained rolling-horizon schedule adjustments",
        "how_used": "Supports queue-related burden when maintenance demand exceeds available execution slots.",
        "strength_of_support": "conceptual_support",
        "limitation": "Queue cost remains a proxy even when queue behavior is realistic.",
        "paper_sentence": "Facility queue delay cost captures the operational inefficiency created by constrained maintenance capacity.",
    },
    {
        "case": "Case 2",
        "ledger_term": "flight_delay_cost",
        "source_name": "European airline delay cost reference values",
        "source_type": "technical report",
        "usable_variable": "Cost of delay by delay type and aircraft category",
        "how_used": "Provides public delay-cost reference ranges for per-minute flight delay penalties.",
        "strength_of_support": "strong_numeric",
        "limitation": "European reference values; airline-specific values differ.",
        "paper_sentence": "Flight delay cost is evaluated using public delay-cost reference values rather than proprietary dispatch accounting.",
    },
    {
        "case": "Case 2",
        "ledger_term": "cancellation_or_mission_loss",
        "source_name": "BTS Airline On-Time Performance Data",
        "source_type": "government dataset",
        "usable_variable": "Cancellations and diversions",
        "how_used": "Supports event counts for cancellation-sensitive loss proxies.",
        "strength_of_support": "benchmark_realism",
        "limitation": "Needs external conversion to cost or utility.",
        "paper_sentence": "Cancellation or mission loss is modeled as a high-severity service disruption proxy rather than a ticket-level cash estimate.",
    },
    {
        "case": "Case 2",
        "ledger_term": "spare_stockout_cost",
        "source_name": "Integrating spare part inventory management and predictive maintenance as a digital supply chain solution",
        "source_type": "peer-reviewed paper",
        "usable_variable": "Inventory-management and predictive-maintenance coupling",
        "how_used": "Supports stockout-related burden when a maintenance action cannot be executed as planned.",
        "strength_of_support": "conceptual_support",
        "limitation": "Cross-domain source, not aviation-only.",
        "paper_sentence": "Spare stockout cost keeps supply-chain feasibility visible in aircraft maintenance evaluation.",
    },
    {
        "case": "Case 2",
        "ledger_term": "deferred_maintenance_risk_cost",
        "source_name": "Condition-Based Maintenance scheduling of an aircraft fleet under partial observability: A Deep Reinforcement Learning approach",
        "source_type": "peer-reviewed paper",
        "usable_variable": "Corrective vs condition-based maintenance consequence gap",
        "how_used": "Supports extra risk burden when needed maintenance is postponed under resource pressure.",
        "strength_of_support": "conceptual_support",
        "limitation": "Case-study-based.",
        "paper_sentence": "Deferred maintenance risk cost quantifies the operational consequence of postponing actions despite deteriorating health.",
    },
    {
        "case": "Case 2",
        "ledger_term": "hi_risk_penalty",
        "source_name": "A Large-Scale Annotated Multivariate Time Series Aviation Maintenance Dataset from the NGAFID",
        "source_type": "open benchmark paper",
        "usable_variable": "Before/after maintenance labels and RUL framing",
        "how_used": "Supports a health-risk proxy tied to real maintenance-event timing.",
        "strength_of_support": "weak_support",
        "limitation": "Health realism only; no economic label.",
        "paper_sentence": "HI risk penalty is retained as a transparent health-severity proxy and is not interpreted as a booked airline expense.",
    },
    {
        "case": "Case 2",
        "ledger_term": "net_system_value",
        "source_name": "Economic Values for FAA Investment and Regulatory Decisions",
        "source_type": "government technical report",
        "usable_variable": "Benefit-cost aggregation framework",
        "how_used": "Supports aggregating service value, delay burden, and maintenance burden into a decision-support score.",
        "strength_of_support": "conceptual_support",
        "limitation": "Framework-level, not airline proprietary valuation.",
        "paper_sentence": "Net system value is used as a transparent decision-support aggregate, not as an audited airline profit statement.",
    },
)


CASE1_TERM_ROWS: tuple[dict[str, str], ...] = (
    {
        "Ledger term": "gross_operating_value",
        "Meaning": "Positive normalized value from sustained profitable production",
        "Case 1 usage": "Captures productive operating value while plant remains up",
        "Case 2 usage": "-",
        "External support": "TEP economic NMPC / TEP benchmark",
        "Calibration status": "normalized_proxy",
    },
    {
        "Ledger term": "production_loss_cost",
        "Meaning": "Lost value during downtime or reduced uptime",
        "Case 1 usage": "Converts downtime into lost productive value",
        "Case 2 usage": "-",
        "External support": "Siemens downtime report",
        "Calibration status": "range_informed_normalized_proxy",
    },
    {
        "Ledger term": "preventive_maintenance_cost",
        "Meaning": "Planned intervention burden",
        "Case 1 usage": "Minor/general/perfect maintenance cost ladder",
        "Case 2 usage": "Scheduled maintenance burden proxy",
        "External support": "Process-industry review / BTS Form 41",
        "Calibration status": "externally_structured_proxy",
    },
    {
        "Ledger term": "corrective_maintenance_cost",
        "Meaning": "Failure-driven or emergency repair burden",
        "Case 1 usage": "Emergency intervention / failure response",
        "Case 2 usage": "Reactive maintenance under fleet disruption",
        "External support": "Process review / BTS Form 41 / fleet scheduling papers",
        "Calibration status": "externally_structured_proxy",
    },
    {
        "Ledger term": "failure_shutdown_cost",
        "Meaning": "High-severity stop or outage burden",
        "Case 1 usage": "Forced production stop under late intervention",
        "Case 2 usage": "-",
        "External support": "Downtime report",
        "Calibration status": "range_informed_normalized_proxy",
    },
    {
        "Ledger term": "logistics_coordination_cost",
        "Meaning": "Coordination overhead from concurrent maintenance",
        "Case 1 usage": "Multi-plant synchronization burden",
        "Case 2 usage": "-",
        "External support": "Supply-chain / spare-management literature",
        "Calibration status": "conceptual_proxy",
    },
    {
        "Ledger term": "shared_crew_cost",
        "Meaning": "Labor and shared maintenance crew burden",
        "Case 1 usage": "Additional burden under simultaneous plant work",
        "Case 2 usage": "-",
        "External support": "Process-industry maintenance cost review",
        "Calibration status": "conceptual_proxy",
    },
    {
        "Ledger term": "spare_stockout_cost",
        "Meaning": "Penalty when required spare is unavailable",
        "Case 1 usage": "Blocks or degrades plant intervention quality",
        "Case 2 usage": "Blocks aircraft maintenance execution",
        "External support": "Spare-inventory / predictive-maintenance integration literature",
        "Calibration status": "conceptual_proxy",
    },
    {
        "Ledger term": "deferred_maintenance_risk_cost",
        "Meaning": "Economic burden of postponing needed maintenance",
        "Case 1 usage": "Escalates when risky deferral persists",
        "Case 2 usage": "Escalates under resource or spare constraints",
        "External support": "PwC PdM report / fleet CBM scheduling papers",
        "Calibration status": "conceptual_proxy",
    },
    {
        "Ledger term": "hi_risk_penalty",
        "Meaning": "Transparent health-severity proxy near failure",
        "Case 1 usage": "Safety-margin term near critical HI",
        "Case 2 usage": "Aircraft health-warning burden term",
        "External support": "Benchmark realism only",
        "Calibration status": "weak_support_proxy",
    },
    {
        "Ledger term": "availability_value",
        "Meaning": "Positive value of keeping aircraft mission-capable",
        "Case 1 usage": "-",
        "Case 2 usage": "Rewards available fleet capacity",
        "External support": "IATA operational availability guidance",
        "Calibration status": "conceptual_proxy",
    },
    {
        "Ledger term": "scheduled_service_value",
        "Meaning": "Positive service-delivery value when planned flying is protected",
        "Case 1 usage": "-",
        "Case 2 usage": "Rewards keeping schedule and preventing service loss",
        "External support": "BTS on-time performance / IATA availability",
        "Calibration status": "benchmark_realism_proxy",
    },
    {
        "Ledger term": "facility_occupation_cost",
        "Meaning": "Burden from occupying scarce maintenance slots",
        "Case 1 usage": "-",
        "Case 2 usage": "Duration-based facility resource cost",
        "External support": "Fleet CBM scheduling papers",
        "Calibration status": "conceptual_proxy",
    },
    {
        "Ledger term": "facility_queue_delay_cost",
        "Meaning": "Burden from waiting for maintenance capacity",
        "Case 1 usage": "-",
        "Case 2 usage": "Queue-time penalty under constrained capacity",
        "External support": "Fleet scheduling / FAA delay propagation framework",
        "Calibration status": "conceptual_proxy",
    },
    {
        "Ledger term": "flight_delay_cost",
        "Meaning": "Delay-minutes penalty",
        "Case 1 usage": "-",
        "Case 2 usage": "Public delay-cost reference applied post hoc",
        "External support": "EUROCONTROL / FAA / BTS",
        "Calibration status": "range_calibrated_proxy",
    },
    {
        "Ledger term": "cancellation_or_mission_loss",
        "Meaning": "High-severity loss when mission or flight is not delivered",
        "Case 1 usage": "-",
        "Case 2 usage": "Cancellation-sensitive service-loss term",
        "External support": "BTS cancellations / fleet scheduling literature",
        "Calibration status": "benchmark_realism_proxy",
    },
    {
        "Ledger term": "net_system_value",
        "Meaning": "Weighted aggregate of open-source-supported proxy ledger terms",
        "Case 1 usage": "Policy-comparison score for plant maintenance decisions",
        "Case 2 usage": "Policy-comparison score for fleet maintenance decisions",
        "External support": "Open-source multi-source aggregation",
        "Calibration status": "posthoc_proxy_only",
    },
)


def support_dir() -> Path:
    SUPPORT_DIR.mkdir(parents=True, exist_ok=True)
    return SUPPORT_DIR


def latest_backup_dir(require_metadata: bool = False) -> Path | None:
    required = ("backup_manifest.json", "backup_file_list.txt", "backup_status.md")
    candidates = sorted(
        (path for path in ROOT_DIR.parent.glob("Code_BACKUP_*") if path.is_dir()),
        key=lambda item: item.name,
    )
    if not require_metadata:
        return candidates[-1] if candidates else None
    valid = [path for path in candidates if all((path / name).exists() for name in required)]
    return valid[-1] if valid else None


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def source_quality_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in SOURCE_RECORDS:
        modes = set(record.support_modes)
        rows.append(
            {
                "source_key": record.key,
                "source_name": record.source_name,
                "source_type": record.source_type,
                "year": record.year,
                "case_support": "; ".join(record.case_support),
                "numerical_calibration": "yes" if "numerical_calibration" in modes else "no",
                "parameter_range": "yes" if "parameter_range" in modes else "no",
                "conceptual_justification": "yes" if "conceptual_justification" in modes else "no",
                "benchmark_realism": "yes" if "benchmark_realism" in modes else "no",
                "sensitivity_analysis_only": "yes" if "sensitivity_analysis_only" in modes else "no",
                "strength_of_support": record.strength,
                "safe_to_cite": "yes" if record.safe_to_cite else "no",
                "limitations": record.limitations,
                "url": record.url,
            }
        )
    return rows


def source_markdown_table(records: Iterable[SourceRecord]) -> str:
    header = [
        "| Source | Type | Year | Case | Ledger terms | Use mode | Safe to cite |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    rows = []
    for record in records:
        rows.append(
            "| {name} | {stype} | {year} | {case} | {ledger} | {modes} | {safe} |".format(
                name=record.source_name,
                stype=record.source_type,
                year=record.year,
                case=", ".join(record.case_support),
                ledger=", ".join(record.ledger_support),
                modes=", ".join(record.support_modes),
                safe="yes" if record.safe_to_cite else "no",
            )
        )
    return "\n".join(header + rows)


def render_source_discovery_log() -> str:
    return textwrap.dedent(
        f"""
        # Source Discovery Log

        - Execution date: generated programmatically from `external_cost_support_data.py`
        - Scope: open-source techno-economic proxy support for Case 1 (TEP / multi-plant maintenance) and Case 2 (fleet maintenance and dispatch)
        - Inclusion rule: prioritize government datasets, peer-reviewed papers, official benchmark papers, official technical reports, and open-source simulator papers
        - Exclusion rule: avoid marketing blogs and paywalled summaries as primary evidence unless no stronger public source exists
        - Strict no-cheating rule: no proprietary CMMS / ERP values are invented; where exact enterprise accounting is unavailable, outputs remain normalized proxy indices

        ## Search Themes

        1. Tennessee Eastman benchmark, simulator, and economically motivated control literature.
        2. Process-industry maintenance cost and downtime evidence.
        3. Airline maintenance cost, operating expense, delay, and availability evidence.
        4. Open PHM / maintenance datasets used only for benchmark realism, not direct airline accounting.

        ## Result Summary

        - Selected sources: {len(SOURCE_RECORDS)}
        - Case 1 supported by: {sum('Case 1' in record.case_support for record in SOURCE_RECORDS)} sources
        - Case 2 supported by: {sum('Case 2' in record.case_support for record in SOURCE_RECORDS)} sources
        - Strong numeric sources: {sum(record.strength == 'strong_numeric' for record in SOURCE_RECORDS)}
        - Range-calibration sources: {sum(record.strength == 'range_calibration' for record in SOURCE_RECORDS)}
        - Benchmark-realism sources: {sum(record.strength == 'benchmark_realism' for record in SOURCE_RECORDS)}

        ## Decision

        The open-source evidence base is strong enough to support a transparent post-hoc proxy ledger for decision evaluation and sensitivity analysis, but not strong enough to claim organization-specific accounting calibration.
        """
    ).strip()


def render_open_source_cost_sources() -> str:
    case1_records = [record for record in SOURCE_RECORDS if "Case 1" in record.case_support]
    case2_records = [record for record in SOURCE_RECORDS if "Case 2" in record.case_support]
    lines = [
        "# Open-Source Cost Sources",
        "",
        "This file inventories sources that are safe to cite when constructing auxiliary techno-economic proxy ledgers.",
        "",
        "## Case 1",
        "",
        source_markdown_table(case1_records),
        "",
        "## Case 2",
        "",
        source_markdown_table(case2_records),
        "",
        "## Source Notes",
        "",
    ]
    for record in SOURCE_RECORDS:
        lines.extend(
            [
                f"### {record.source_name}",
                f"- URL: {record.url}",
                f"- Citation: {record.citation}",
                f"- Variables: {record.variables_available}",
                f"- Supports: {', '.join(record.ledger_support)}",
                f"- Limitations: {record.limitations}",
                f"- Notes: {record.notes}",
                "",
            ]
        )
    return "\n".join(lines).strip()


def render_source_limitations() -> str:
    strong = [record.source_name for record in SOURCE_RECORDS if record.strength == "strong_numeric"]
    range_only = [record.source_name for record in SOURCE_RECORDS if record.strength == "range_calibration"]
    weak = [record.source_name for record in SOURCE_RECORDS if record.strength == "weak_support"]
    benchmark = [record.source_name for record in SOURCE_RECORDS if record.strength == "benchmark_realism"]
    return textwrap.dedent(
        f"""
        # Source Limitations

        ## What is strong

        - Strong numeric support comes mainly from BTS Form 41 / P-5.2 / P-6 and EUROCONTROL delay-cost references.
        - These sources justify public cost structure anchors and delay sensitivity ranges for Case 2.

        ## What is only range-calibration

        {chr(10).join(f"- {name}" for name in range_only)}

        These sources help bracket relative burden and scenario orderings, but they do not produce component-level, organization-specific accounting entries.

        ## What is conceptual only

        - Most Case 1 plant-maintenance terms remain conceptually supported rather than numerically calibrated because public process-plant maintenance ledgers are rare.
        - Availability value, deferred maintenance risk, and implementation-gap framing in Case 2 also remain partly conceptual.

        ## Benchmark-realism-only sources

        {chr(10).join(f"- {name}" for name in benchmark)}

        These sources support health and scheduling realism, not direct economic calibration.

        ## Weakest terms

        {chr(10).join(f"- {name}" for name in weak)}

        HI-linked penalty terms should be presented as transparent safety or health-severity proxies, not as booked financial costs.

        ## Paper-safe interpretation

        The resulting proxy ledgers are suitable for:
        - decision evaluation,
        - sensitivity analysis,
        - auditability assessment,
        - implementation-gap quantification.

        They are not sufficient for:
        - exact airline or plant P&L reconstruction,
        - procurement-grade maintenance budgeting,
        - site-specific ROI claims without private data recalibration.
        """
    ).strip()


def render_case1_model_doc() -> str:
    return textwrap.dedent(
        """
        # Case 1 Auxiliary Cost Model

        This model provides a normalized techno-economic proxy ledger for the Tennessee Eastman / multi-plant maintenance setting.

        ## Design principle

        - Do not pretend to recover proprietary plant accounting.
        - Preserve ledger transparency for production value, downtime, maintenance burden, stockout pressure, and health-risk escalation.
        - Keep every coefficient configurable in YAML.

        ## Ledger terms

        1. `gross_operating_value`
        2. `production_loss_cost`
        3. `preventive_maintenance_cost`
        4. `corrective_maintenance_cost`
        5. `failure_shutdown_cost`
        6. `logistics_coordination_cost`
        7. `shared_crew_cost`
        8. `spare_stockout_cost`
        9. `deferred_maintenance_risk_cost`
        10. `hi_risk_penalty`
        11. `net_system_value`

        ## Interpretation

        - `gross_operating_value` rewards kept production.
        - `production_loss_cost` converts downtime and lower uptime into lost value.
        - `preventive_maintenance_cost` grows from `minor` to `perfect`.
        - `corrective_maintenance_cost` and `failure_shutdown_cost` spike under `emergency` or failure.
        - `logistics_coordination_cost` and `shared_crew_cost` scale with concurrent work.
        - `spare_stockout_cost` makes inventory infeasibility auditable.
        - `deferred_maintenance_risk_cost` and `hi_risk_penalty` preserve health-risk visibility even when no enterprise cost book exists.

        ## Important limitation

        These values are normalized techno-economic proxy values, not plant-specific accounting data.
        """
    ).strip()


def render_case2_model_doc() -> str:
    return textwrap.dedent(
        """
        # Case 2 Auxiliary Cost Model

        This model provides a normalized techno-economic proxy ledger for fleet-scale aircraft maintenance and dispatch coordination.

        ## Design principle

        - Keep health realism, delay realism, and fleet capacity realism separate from proprietary airline accounting.
        - Use public maintenance-expense and delay references only as anchors for relative ordering and sensitivity.
        - Keep all coefficients configurable in YAML and mark post-hoc outputs clearly.

        ## Ledger terms

        1. `availability_value`
        2. `scheduled_service_value`
        3. `preventive_maintenance_cost`
        4. `corrective_maintenance_cost`
        5. `failure_cost`
        6. `facility_occupation_cost`
        7. `facility_queue_delay_cost`
        8. `flight_delay_cost`
        9. `cancellation_or_mission_loss`
        10. `spare_stockout_cost`
        11. `deferred_maintenance_risk_cost`
        12. `hi_risk_penalty`
        13. `net_system_value`

        ## Interpretation

        - `availability_value` and `scheduled_service_value` represent the benefit of keeping aircraft mission-capable.
        - `preventive_maintenance_cost` and `corrective_maintenance_cost` preserve the difference between routine and failure-driven action.
        - `facility_occupation_cost` and `facility_queue_delay_cost` expose constrained maintenance capacity.
        - `flight_delay_cost` and `cancellation_or_mission_loss` connect maintenance choices to service disruption.
        - `spare_stockout_cost`, `deferred_maintenance_risk_cost`, and `hi_risk_penalty` keep execution gaps auditable.

        ## Important limitation

        Use external evidence only to support reasonable parameter ranges. Do not claim exact airline-specific cost values unless the source explicitly supports that.
        """
    ).strip()


def render_implementation_gap_doc() -> str:
    return textwrap.dedent(
        """
        # Maintenance Implementation Gap Model

        ## Definitions

        - Maintenance ambition: the intervention preferred if resources, spares, cooldown limits, and facility congestion were absent.
        - Executable maintenance: the intervention actually taken after feasibility shielding.
        - Implementation gap: the measurable difference between the desired and executed intervention streams.

        ## Metrics

        1. `blocked_intervention_count`
        2. `delayed_intervention_count`
        3. `capacity_block_count`
        4. `spare_block_count`
        5. `cooldown_block_count`
        6. `budget_block_count`
        7. `accumulated_hi_risk_due_to_gap`
        8. `economic_loss_due_to_gap`
        9. `gap_rate`
        10. `gap_severity_score`

        ## Interpretation

        This model should be reported as a transparency layer on top of the existing GSL-DQN logic. It does not prove that a decision is globally optimal; it exposes where operational constraints prevent the chosen strategic action from being executed.
        """
    ).strip()


def render_integration_plan() -> str:
    return textwrap.dedent(
        """
        # Integration Plan With Existing Reward Ledger

        ## Current reward-ledger locations

        - Notebook cell 115 reconstructs scalar reward from `gross_profit`, `logistics_cost`, `pm_cost`, `fail_cost`, `stockout_cost`, `hi_penalty`, `risk_penalty`, and `early_budget_penalty`.
        - Notebook cells 152, 157, 158, and 160 define the audit vignette, ledger-aligned DQN heads, governance-conditioned weighting, and environment factory assumptions.
        - Notebook cells 39-63 and 196-284 generate ledger and governance figures from historical or replayed outputs.

        ## Current ledger terms already present

        - `gross_profit`
        - `logistics_cost`
        - `pm_cost`
        - `fail_cost`
        - `stockout_cost`
        - `hi_penalty`
        - `risk_penalty`
        - `early_budget_penalty`

        ## Missing economic terms relative to the external proxy layer

        Case 1 additions:
        - `production_loss_cost`
        - `corrective_maintenance_cost`
        - `failure_shutdown_cost`
        - `shared_crew_cost`
        - `deferred_maintenance_risk_cost`

        Case 2 additions:
        - `availability_value`
        - `scheduled_service_value`
        - `facility_occupation_cost`
        - `facility_queue_delay_cost`
        - `flight_delay_cost`
        - `cancellation_or_mission_loss`

        ## Safest insertion strategy

        1. Preserve the existing training reward and environment reward function unchanged by default.
        2. Export step-wise or episode-wise trajectory summaries from current evaluation wrappers when available.
        3. Apply `case1_tep_cost_proxy.py` and `case2_fleet_cost_proxy.py` post hoc to those trajectories.
        4. Use the external proxy outputs for:
           - audit tables,
           - sensitivity analysis,
           - claim-evidence mapping,
           - limitation-aware paper figures.
        5. Only enable training-time reward modification behind an explicit config gate.

        ## Recommended config gate

        ```yaml
        use_external_cost_proxy: false
        external_cost_proxy_mode: posthoc
        ```

        Supported modes:
        - `disabled`
        - `posthoc`
        - `training_reward_experimental`

        ## Strict interpretation

        The external proxy layer should be reported as post-hoc decision support unless a separate experimental section explicitly documents a controlled training-reward change.
        """
    ).strip()


def render_paper_subsection() -> str:
    return textwrap.dedent(
        r"""
        \subsection{Open-source auxiliary techno-economic proxy ledger}
        Because proprietary CMMS, ERP, labor, and spare-part accounting records are not publicly available for either benchmark, this study does not claim company-specific cost calibration. Instead, we construct auxiliary techno-economic proxy ledgers from open-source evidence: the Tennessee Eastman benchmark and its open simulators for Case~1; public airline operating-expense, delay, and availability references for Case~2; and peer-reviewed maintenance scheduling literature for both domains. The role of these proxies is to preserve decision transparency, auditability, and sensitivity analysis under resource pressure, rather than to reconstruct an exact enterprise profit-and-loss statement. All proxy coefficients are configurable, the strongest public sources are used only where their scope is appropriate, and benchmark-realism sources such as NGAFID and C-MAPSS are kept separate from airline economics.
        """
    ).strip()


def render_paper_limitation() -> str:
    return textwrap.dedent(
        r"""
        The cost parameters used in this study are normalized techno-economic proxies rather than proprietary accounting records. They are constructed from open-source benchmarks, public operating-cost data, maintenance scheduling literature, and industrial downtime reports. Therefore, the results should be interpreted as evidence-supported decision-system validation rather than site-specific economic optimization. Industrial deployment would require recalibration using CMMS, ERP, spare-part, labor, downtime, and production-value records from the target organization.
        """
    ).strip()


def render_paper_table_open_source_cost_support() -> str:
    rows = []
    for record in SOURCE_RECORDS:
        rows.append(
            r"{case} & {source} & {variable} & {ledger} & {usage} & {limitation} \\".format(
                case=", ".join(record.case_support),
                source=record.source_name.replace("&", r"\&"),
                variable=record.variables_available.replace("&", r"\&"),
                ledger=", ".join(record.ledger_support).replace("&", r"\&"),
                usage=", ".join(record.support_modes).replace("_", r"\_"),
                limitation=record.limitations.replace("&", r"\&"),
            )
        )
    body = "\n".join(rows)
    return textwrap.dedent(
        rf"""
        \begin{{tabular}}{{p{{1.5cm}}p{{3.8cm}}p{{3.8cm}}p{{3.5cm}}p{{2.5cm}}p{{4.0cm}}}}
        \hline
        Case & Open-source evidence & Supported decision variable & Supported ledger term & Usage & Limitation \\
        \hline
        {body}
        \hline
        \end{{tabular}}
        """
    ).strip()


def render_paper_table_terms() -> str:
    rows = []
    for row in CASE1_TERM_ROWS:
        rows.append(
            r"{term} & {meaning} & {case1} & {case2} & {support} & {status} \\".format(
                term=row["Ledger term"].replace("_", r"\_"),
                meaning=row["Meaning"].replace("&", r"\&"),
                case1=row["Case 1 usage"].replace("&", r"\&"),
                case2=row["Case 2 usage"].replace("&", r"\&"),
                support=row["External support"].replace("&", r"\&"),
                status=row["Calibration status"].replace("_", r"\_"),
            )
        )
    body = "\n".join(rows)
    return textwrap.dedent(
        rf"""
        \begin{{tabular}}{{p{{3.0cm}}p{{3.5cm}}p{{3.5cm}}p{{3.5cm}}p{{3.2cm}}p{{2.8cm}}}}
        \hline
        Ledger term & Meaning & Case 1 usage & Case 2 usage & External support & Calibration status \\
        \hline
        {body}
        \hline
        \end{{tabular}}
        """
    ).strip()


def _latest_sensitivity_summary_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    case1_path = support_dir() / "cost_sensitivity_case1.csv"
    case2_path = support_dir() / "cost_sensitivity_case2.csv"
    rows1: list[dict[str, Any]] = []
    rows2: list[dict[str, Any]] = []
    if case1_path.exists():
        with case1_path.open("r", encoding="utf-8", newline="") as handle:
            rows1 = list(csv.DictReader(handle))
    if case2_path.exists():
        with case2_path.open("r", encoding="utf-8", newline="") as handle:
            rows2 = list(csv.DictReader(handle))
    return rows1, rows2


def render_final_report() -> str:
    case1_rows, case2_rows = _latest_sensitivity_summary_rows()
    backup_dir = latest_backup_dir(require_metadata=True) or latest_backup_dir()
    backup_metadata_complete = bool(
        backup_dir
        and all((backup_dir / name).exists() for name in ("backup_manifest.json", "backup_file_list.txt", "backup_status.md"))
    )
    backup_display = str(backup_dir) if backup_dir else "not found"
    strong_terms = sorted(
        {
            row["ledger_term"]
            for row in LEDGER_MAPPING_ROWS
            if row["strength_of_support"] in {"strong_numeric", "range_calibration"}
        }
    )
    weak_terms = sorted(
        {
            row["ledger_term"]
            for row in LEDGER_MAPPING_ROWS
            if row["strength_of_support"] in {"conceptual_support", "weak_support", "benchmark_realism"}
        }
    )
    return textwrap.dedent(
        f"""
        # Final External Cost Support Report

        ## 1. Backup

        - Latest strict backup before this stage: `{backup_display}`
        - Backup metadata complete: `{str(backup_metadata_complete).lower()}`

        ## 2. Sources discovered

        - Total selected sources: {len(SOURCE_RECORDS)}
        - Government datasets / technical reports: {sum(record.source_type.startswith('government') for record in SOURCE_RECORDS)}
        - Peer-reviewed sources: {sum('peer-reviewed' in record.source_type for record in SOURCE_RECORDS)}
        - Open benchmark or benchmark-paper sources: {sum(record.source_type in {'open benchmark paper', 'government dataset'} for record in SOURCE_RECORDS)}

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

        {chr(10).join(f"- {term}" for term in strong_terms)}

        ## 7. Ledger terms supported only by conceptual or weak evidence

        {chr(10).join(f"- {term}" for term in weak_terms)}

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

        - Case 1 rows generated: {len(case1_rows)}
        - Case 2 rows generated: {len(case2_rows)}
        - These outputs are explicitly labeled as `illustrative_proxy_test_not_main_result` unless fresh evaluation trajectories become available.
        """
    ).strip()


def write_static_support_files() -> list[Path]:
    out_dir = support_dir()
    paths = [
        out_dir / "source_discovery_log.md",
        out_dir / "open_source_cost_sources.md",
        out_dir / "source_quality_matrix.csv",
        out_dir / "source_to_ledger_mapping.csv",
        out_dir / "source_limitations.md",
        out_dir / "case1_tep_auxiliary_cost_model.md",
        out_dir / "case2_fleet_auxiliary_cost_model.md",
        out_dir / "maintenance_implementation_gap_model.md",
        out_dir / "integration_plan_with_existing_reward_ledger.md",
        out_dir / "paper_table_open_source_cost_support.tex",
        out_dir / "paper_table_cost_proxy_terms.tex",
        out_dir / "paper_subsection_auxiliary_cost_model.tex",
        out_dir / "paper_limitation_cost_proxy.tex",
    ]
    _write_text(paths[0], render_source_discovery_log())
    _write_text(paths[1], render_open_source_cost_sources())
    _write_csv(
        paths[2],
        source_quality_rows(),
        [
            "source_key",
            "source_name",
            "source_type",
            "year",
            "case_support",
            "numerical_calibration",
            "parameter_range",
            "conceptual_justification",
            "benchmark_realism",
            "sensitivity_analysis_only",
            "strength_of_support",
            "safe_to_cite",
            "limitations",
            "url",
        ],
    )
    _write_csv(
        paths[3],
        LEDGER_MAPPING_ROWS,
        [
            "case",
            "ledger_term",
            "source_name",
            "source_type",
            "usable_variable",
            "how_used",
            "strength_of_support",
            "limitation",
            "paper_sentence",
        ],
    )
    _write_text(paths[4], render_source_limitations())
    _write_text(paths[5], render_case1_model_doc())
    _write_text(paths[6], render_case2_model_doc())
    _write_text(paths[7], render_implementation_gap_doc())
    _write_text(paths[8], render_integration_plan())
    _write_text(paths[9], render_paper_table_open_source_cost_support())
    _write_text(paths[10], render_paper_table_terms())
    _write_text(paths[11], render_paper_subsection())
    _write_text(paths[12], render_paper_limitation())
    return paths


def write_final_report() -> Path:
    path = support_dir() / "FINAL_EXTERNAL_COST_SUPPORT_REPORT.md"
    _write_text(path, render_final_report())
    return path


def write_catalog_snapshot() -> Path:
    path = support_dir() / "source_catalog_snapshot.json"
    payload = [record.__dict__ for record in SOURCE_RECORDS]
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path
