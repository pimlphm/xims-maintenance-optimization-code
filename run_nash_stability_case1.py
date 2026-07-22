from __future__ import annotations

import json
import sys

import predictive_loop_core as core
import nash_stability_metrics as metrics


def main() -> int:
    timestamp = core.now_timestamp()
    metrics.write_case_methodology_docs()
    results_df = metrics.run_local_no_maintenance_nash_audit("Case 1")
    outputs = metrics.write_case_outputs("Case 1", results_df, timestamp)
    metrics.build_report_and_paper_subsection()
    print(json.dumps({key: str(value) for key, value in outputs.items()}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
