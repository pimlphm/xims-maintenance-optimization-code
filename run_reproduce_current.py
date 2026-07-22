from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import predictive_loop_core as core


def main() -> int:
    parser = argparse.ArgumentParser(description="Predictive-loop reproducibility wrapper.")
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--timestamp", default=core.now_timestamp())
    args = parser.parse_args()

    run_dir = core.ensure_dir(core.OUTPUT_ROOT / args.timestamp / "reproduce_current")
    dependency_items = core.expected_dependencies()
    smoke_error = core.bootstrap_smoke_error()
    historical_metrics = core.aggregate_case_metrics()

    blocked = any(
        item.required_for_smoke and not item.exists_at_historical_path for item in dependency_items
    ) or int(smoke_error["returncode"]) != 0
    metrics_rows = list(historical_metrics)
    metrics_rows.append(
        {
            "case": "Case 1 + Case 2",
            "method": f"{args.mode}_reproduction_attempt",
            "status": "blocked" if blocked else "completed",
            "source": "run_reproduce_current.py",
            "cumulative_net_reward": None,
            "cumulative_failure_cost": None,
            "cumulative_pm_cost": None,
            "maintenance_count": None,
            "mean_hi": None,
            "safety_score": None,
            "valid_action_violation_count": None,
            "valid_action_violation_rate": None,
            "ledger_reconstruction_error": None,
            "mask_reason_coverage": None,
            "governance_profile_used": None,
            "seed": None,
            "notes": smoke_error["error_text"].splitlines()[0] if smoke_error["error_text"] else "No error text",
        }
    )

    metrics_json = {
        "timestamp": args.timestamp,
        "mode": args.mode,
        "blocked": blocked,
        "historical_metrics": historical_metrics,
        "dependency_items": [item.__dict__ for item in dependency_items],
        "smoke_error": smoke_error,
    }

    core.write_text(run_dir / "environment_info.txt", core.environment_info_text())
    core.write_csv(run_dir / "metrics_current.csv", metrics_rows)
    core.write_json(run_dir / "metrics_current.json", metrics_json)
    core.write_text(run_dir / "run_log.md", core.generate_run_log(args.timestamp, args.mode, dependency_items, smoke_error))
    core.write_text(run_dir / "figure_inventory.md", core.generate_figure_inventory())

    if blocked:
        core.write_text(run_dir / "BLOCKER_REPORT.md", core.generate_blocker_report(args.timestamp, dependency_items, smoke_error))
    else:
        core.write_text(run_dir / "BLOCKER_REPORT.md", "# BLOCKER REPORT\n\nNo blocker encountered.\n")

    artifact_paths = core.generate_all_static_artifacts(run_dir)
    core.write_json(
        run_dir / "artifact_manifest.json",
        {
            "run_dir": str(run_dir),
            "artifacts": {name: str(path) for name, path in artifact_paths.items()},
        },
    )

    print(json.dumps({"run_dir": str(run_dir), "blocked": blocked}, indent=2))
    return 1 if blocked else 0


if __name__ == "__main__":
    sys.exit(main())
