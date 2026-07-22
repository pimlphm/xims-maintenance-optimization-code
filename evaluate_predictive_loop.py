from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import predictive_loop_core as core


def external_cost_proxy_status() -> dict[str, object]:
    config = core.load_config()
    support_dir = core.CODE_DIR / str(config.get("external_cost_support_dir", "external_economic_support"))
    final_report = support_dir / "FINAL_EXTERNAL_COST_SUPPORT_REPORT.md"
    summary = support_dir / "cost_sensitivity_summary.md"
    illustrative_only = None
    if summary.exists():
        try:
            illustrative_only = "illustrative_proxy_test_not_main_result" in summary.read_text(encoding="utf-8")
        except Exception:
            illustrative_only = None
    return {
        "use_external_cost_proxy": bool(config.get("use_external_cost_proxy", False)),
        "mode": str(config.get("external_cost_proxy_mode", "disabled")),
        "support_dir": str(support_dir),
        "final_report": str(final_report) if final_report.exists() else None,
        "cost_sensitivity_summary": str(summary) if summary.exists() else None,
        "illustrative_only": illustrative_only,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate predictive-loop engineering artifacts.")
    parser.add_argument("--run-dir", default=None, help="Optional reproduce_current run directory")
    args = parser.parse_args()

    run_dir = Path(args.run_dir) if args.run_dir else core.latest_reproduce_dir()
    artifacts = core.generate_all_static_artifacts(run_dir)
    completeness = {str(path): ok for path, ok in core.required_outputs_nonempty()}
    payload = {
        "run_dir": str(run_dir) if run_dir else None,
        "artifacts": {name: str(path) for name, path in artifacts.items()},
        "completeness": completeness,
        "external_cost_proxy": external_cost_proxy_status(),
    }
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
