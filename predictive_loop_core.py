from __future__ import annotations

import ast
import csv
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import textwrap
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import yaml


CODE_DIR = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("XIMS_DATA_ROOT", str(Path(__file__).resolve().parent / "data")))
NOTEBOOK_PATH = CODE_DIR / "Optimized_maintenance_2002_fullrun_latest.ipynb"
CONFIG_PATH = CODE_DIR / "configs" / "predictive_loop_config.yaml"
OUTPUT_ROOT = CODE_DIR / "outputs" / "predictive_loop"

CASE1_EXPECTED_ROOT = Path(
    r"<NGAFID_DATA_DIR>"
)
CASE2_EXPECTED_ROOTS = [
    Path(r"<NGAFID_DATA_DIR>"),
    Path(r"<NGAFID_DATA_DIR>"),
]
HISTORICAL_FIGURES_DIR = Path(
    r"<FIGURE_SOURCE_DIR>"
)

LEDGER_KEYS = [
    "gross_profit",
    "logistics_cost",
    "pm_cost",
    "fail_cost",
    "stockout_cost",
    "hi_penalty",
    "risk_penalty",
    "early_budget_penalty",
]

REQUIRED_OUTPUT_FILES = [
    CODE_DIR / "predictive_loop_project_map.md",
    CODE_DIR / "PREDICTIVE_LOOP_ENGINEERING_FOR_PDM.md",
    CODE_DIR / "data_index_predictive_loop.csv",
    CODE_DIR / "leakage_audit_report.md",
    CODE_DIR / "paper_results_summary.md",
    CODE_DIR / "claim_evidence_matrix.md",
    CODE_DIR / "figure_manifest.md",
    CODE_DIR / "table_case1_benchmark.csv",
    CODE_DIR / "table_case2_benchmark.csv",
    CODE_DIR / "table_ablation.csv",
    CODE_DIR / "table_governance_sensitivity.csv",
    CODE_DIR / "audit_vignette_case1.md",
    CODE_DIR / "audit_vignette_case2.md",
]


@dataclass
class DependencyItem:
    case: str
    expected_name: str
    category: str
    exists_at_historical_path: bool
    matched_paths: list[str]
    notes: str
    required_for_smoke: bool = True


def now_timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def load_config() -> dict[str, Any]:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def load_notebook() -> dict[str, Any]:
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: Iterable[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = rows or []
    if fieldnames is None:
        fieldnames = []
        seen: list[str] = []
        for row in rows:
            for key in row.keys():
                if key not in seen:
                    seen.append(key)
        fieldnames = seen
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def runtime_paths() -> dict[str, Any]:
    return load_config().get("runtime_paths", {})


def latest_backup_dir() -> Path | None:
    candidates = sorted(
        CODE_DIR.parent.glob("Code_BACKUP_*"),
        key=lambda item: item.name,
    )
    return candidates[-1] if candidates else None


def latest_reproduce_dir() -> Path | None:
    base = OUTPUT_ROOT
    if not base.exists():
        return None
    candidates = []
    for child in base.iterdir():
        if child.is_dir():
            sub = child / "reproduce_current"
            if sub.exists():
                candidates.append(sub)
    candidates.sort(key=lambda item: item.parent.name)
    return candidates[-1] if candidates else None


def notebook_cell_source(cell: dict[str, Any]) -> str:
    return "".join(cell.get("source", []))


def cell_output_stream_text(cell: dict[str, Any]) -> str:
    parts: list[str] = []
    for out in cell.get("outputs", []):
        if out.get("output_type") == "stream":
            text = out.get("text", "")
            if isinstance(text, list):
                text = "".join(text)
            parts.append(str(text))
    return "\n".join(parts)


def cell_html_tables(cell: dict[str, Any]) -> list[pd.DataFrame]:
    tables: list[pd.DataFrame] = []
    for out in cell.get("outputs", []):
        data = out.get("data", {})
        if "text/html" in data:
            html = data["text/html"]
            if isinstance(html, list):
                html = "".join(html)
            tables.extend(pd.read_html(io.StringIO(str(html))))
    return tables


def parse_stream_table(text: str, title_prefix: str) -> pd.DataFrame:
    lines = text.splitlines()
    start = None
    for index, line in enumerate(lines):
        if line.strip().startswith(title_prefix):
            start = index + 1
            break
    if start is None:
        raise ValueError(f"Could not find table title: {title_prefix}")
    body = "\n".join(line for line in lines[start:] if line.strip())
    return pd.read_fwf(io.StringIO(body))


def safe_float(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except Exception:
        return None


def nearest_heading(cells: list[dict[str, Any]], cell_index: int) -> str:
    for index in range(cell_index, -1, -1):
        cell = cells[index]
        if cell.get("cell_type") != "markdown":
            continue
        lines = [line.strip() for line in notebook_cell_source(cell).splitlines() if line.strip().startswith("#")]
        if lines:
            return lines[-1].lstrip("#").strip()
    return "Unlabeled cell"


def summarize_notebook() -> dict[str, Any]:
    nb = load_notebook()
    cells = nb["cells"]
    code_cells = [(idx, cell) for idx, cell in enumerate(cells) if cell.get("cell_type") == "code"]
    markdown_cells = [(idx, cell) for idx, cell in enumerate(cells) if cell.get("cell_type") == "markdown"]
    imports: set[str] = set()
    classes: set[str] = set()
    functions: set[str] = set()
    for idx, cell in code_cells:
        source = notebook_cell_source(cell)
        try:
            tree = ast.parse(source)
        except Exception:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                imports.add(node.module or "")
            elif isinstance(node, ast.ClassDef):
                classes.add(node.name)
            elif isinstance(node, ast.FunctionDef):
                functions.add(node.name)
    output_summary = []
    saved_paths: list[dict[str, Any]] = []
    saved_pattern = re.compile(r"(?:Saved:|generated at )\s*(.+)")
    seen_saved: set[tuple[int, str]] = set()
    for idx, cell in code_cells:
        stream = cell_output_stream_text(cell)
        if stream.strip():
            output_summary.append(
                {
                    "cell_index": idx,
                    "heading": nearest_heading(cells, idx),
                    "stream_preview": stream.strip().splitlines()[0][:200],
                }
            )
        for line in stream.splitlines():
            match = saved_pattern.search(line)
            if match:
                raw_path = match.group(1).strip()
                candidate_paths = [raw_path]
                if raw_path.startswith("[") and raw_path.endswith("]"):
                    try:
                        parsed = ast.literal_eval(raw_path)
                        if isinstance(parsed, list):
                            candidate_paths = [str(item) for item in parsed]
                    except Exception:
                        candidate_paths = [raw_path]
                for candidate in candidate_paths:
                    key = (idx, candidate)
                    if key in seen_saved:
                        continue
                    seen_saved.add(key)
                    saved_paths.append(
                        {
                            "cell_index": idx,
                            "heading": nearest_heading(cells, idx),
                            "historical_path": candidate,
                            "source_type": classify_output_source(candidate, nearest_heading(cells, idx), stream),
                        }
                    )
    return {
        "cell_count": len(cells),
        "code_cell_count": len(code_cells),
        "markdown_cell_count": len(markdown_cells),
        "imports": sorted(imports),
        "classes": sorted(classes),
        "functions": sorted(functions),
        "output_summary": output_summary,
        "saved_paths": saved_paths,
    }


def classify_output_source(path_text: str, heading: str, stream_text: str) -> str:
    haystack = " ".join([path_text.lower(), heading.lower(), stream_text.lower()])
    if "demo" in haystack or "illustrative" in haystack or "example hi-to-ledger" in haystack:
        return "illustrative demo"
    if "proxy" in haystack or "ablation" in haystack or "semantic stability" in haystack:
        return "proxy"
    return "real rollout (historical notebook output)"


def search_data_root(patterns: list[str]) -> dict[str, list[str]]:
    matches: dict[str, list[str]] = {pattern: [] for pattern in patterns}
    lowered = {pattern: pattern.lower() for pattern in patterns}
    for root, _, files in os.walk(DATA_ROOT):
        for filename in files:
            lower_name = filename.lower()
            full_path = str(Path(root) / filename)
            for pattern, lower_pattern in lowered.items():
                if _search_token_matches(lower_pattern, lower_name):
                    matches[pattern].append(full_path)
    return matches


def _search_token_matches(pattern: str, lower_name: str) -> bool:
    if lower_name == pattern or lower_name.endswith(pattern):
        return True
    boundary_pattern = rf"(^|[^a-z0-9]){re.escape(pattern)}([^a-z0-9]|$)"
    return re.search(boundary_pattern, lower_name) is not None


def expected_dependencies() -> list[DependencyItem]:
    cfg = load_config()
    patterns = cfg["dependency_scan"]["search_tokens"]
    matches = search_data_root(patterns)
    items: list[DependencyItem] = []
    for spec in cfg["dependency_scan"]["expected_items"]:
        expected_path = Path(spec["historical_path"])
        token_hits = []
        for token in spec["search_tokens"]:
            token_hits.extend(matches.get(token, []))
        seen = sorted(set(token_hits))
        items.append(
            DependencyItem(
                case=spec["case"],
                expected_name=spec["expected_name"],
                category=spec["category"],
                exists_at_historical_path=expected_path.exists(),
                matched_paths=seen,
                notes=spec["notes"],
                required_for_smoke=bool(spec.get("required_for_smoke", True)),
            )
        )
    return items


def run_python_command(command: list[str]) -> tuple[int, str, str]:
    completed = subprocess.run(
        command,
        cwd=str(CODE_DIR),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return completed.returncode, completed.stdout, completed.stderr


def bootstrap_smoke_error() -> dict[str, str]:
    compat_info = prepare_runtime_compat()
    nb = load_notebook()
    cell = nb["cells"][7]
    source = "\n".join(
        line for line in notebook_cell_source(cell).splitlines() if not line.strip().startswith("%")
    )
    source = rewrite_runtime_paths_in_source(source)
    runner = (
        "import sys\n"
        "import traceback\n"
        "if hasattr(sys.stdout, 'reconfigure'):\n"
        "    sys.stdout.reconfigure(encoding='utf-8', errors='replace')\n"
        "if hasattr(sys.stderr, 'reconfigure'):\n"
        "    sys.stderr.reconfigure(encoding='utf-8', errors='replace')\n"
        "ns = {}\n"
        f"source = {source!r}\n"
        "tr<LOCAL_PATH>"
        "    exec(source, ns, ns)\n"
        "except Exception as ex<LOCAL_PATH>"
        "    print(type(exc).__name__ + ': ' + str(exc))\n"
        "    print('TRACEBACK_START')\n"
        "    print(traceback.format_exc())\n"
        "    raise\n"
    )
    returncode, stdout, stderr = run_python_command(["py", "-c", runner])
    error_text = stderr.strip() or stdout.strip()
    return {
        "command": "py -c \"exec(sanitized notebook bootstrap cell 7)\"",
        "returncode": str(returncode),
        "stdout": stdout.strip(),
        "stderr": stderr.strip(),
        "error_text": error_text,
        "compat_preparation": json.dumps(compat_info, ensure_ascii=False),
    }


def clip_governance_weights(weights: dict[str, float], clip_ranges: dict[str, list[float]]) -> dict[str, float]:
    clipped: dict[str, float] = {}
    for key, value in weights.items():
        low, high = clip_ranges.get(key, [value, value])
        clipped[key] = min(max(float(value), float(low)), float(high))
    return clipped


def mask_infeasible_actions(valid_actions: list[int], n_actions: int) -> list[bool]:
    mask = [False] * int(n_actions)
    for action in valid_actions:
        if 0 <= int(action) < n_actions:
            mask[int(action)] = True
    return mask


def valid_action_violation_count(chosen_actions: Iterable[int], masks: Iterable[list[bool]]) -> int:
    violations = 0
    for action, mask in zip(chosen_actions, masks):
        if int(action) < 0 or int(action) >= len(mask) or not mask[int(action)]:
            violations += 1
    return violations


def reconstruct_scalar_reward(ledger: dict[str, float], weights: dict[str, float], reward_scale: float = 1.0) -> float:
    gross = weights.get("w_profit", 1.0) * ledger.get("gross_profit", 0.0)
    costs = (
        weights.get("w_logistics", 1.0) * ledger.get("logistics_cost", 0.0)
        + weights.get("w_maint", 1.0) * ledger.get("pm_cost", 0.0)
        + weights.get("w_fail", 1.0) * ledger.get("fail_cost", 0.0)
        + weights.get("w_stockout", 1.0) * ledger.get("stockout_cost", 0.0)
        + weights.get("w_hi", 1.0) * (ledger.get("hi_penalty", 0.0) + ledger.get("risk_penalty", 0.0))
        + ledger.get("early_budget_penalty", 0.0)
    )
    return (gross - costs) / max(float(reward_scale), 1e-6)


def extract_case_rollout_tables() -> dict[str, pd.DataFrame]:
    nb = load_notebook()
    return {
        "case1_rollout": parse_stream_table(
            cell_output_stream_text(nb["cells"][25]),
            "===== Case 1 Full Rollout Table",
        ),
        "case2_rollout": parse_stream_table(
            cell_output_stream_text(nb["cells"][27]),
            "===== Case 2 Full Rollout Table",
        ),
        "case2_no_maint": parse_stream_table(
            cell_output_stream_text(nb["cells"][29]),
            "===== Case 2 No-Maint Baseline Full Rollout Table",
        ),
    }


def extract_ablation_tables() -> dict[str, pd.DataFrame]:
    nb = load_notebook()
    tables = cell_html_tables(nb["cells"][168])
    if len(tables) < 2:
        raise ValueError("Expected two HTML tables in cell 168")
    return {"case1": clean_table_frame(tables[0]), "case2": clean_table_frame(tables[1])}


def extract_governance_phase_tables() -> dict[str, pd.DataFrame]:
    nb = load_notebook()
    tables = cell_html_tables(nb["cells"][163])
    if len(tables) < 2:
        raise ValueError("Expected two HTML tables in cell 163")
    return {"case1": clean_table_frame(tables[0]), "case2": clean_table_frame(tables[1])}


def extract_robustness_summary() -> dict[str, Any]:
    nb = load_notebook()
    stream = cell_output_stream_text(nb["cells"][150]).strip()
    payload = stream.split("Robustness summary:", 1)[-1].strip()
    payload = payload.replace("'", '"')
    return json.loads(payload)


def extract_case1_audit_text() -> str:
    nb = load_notebook()
    return cell_output_stream_text(nb["cells"][152]).strip()


def aggregate_case_metrics() -> list[dict[str, Any]]:
    tables = extract_case_rollout_tables()
    ablations = extract_ablation_tables()
    case1_rollout = tables["case1_rollout"].copy()
    case2_rollout = tables["case2_rollout"].copy()
    case2_none = tables["case2_no_maint"].copy()

    case1_row = {
        "case": "Case 1",
        "method": "GSL-DQN",
        "status": "historical_notebook_output",
        "source": "Notebook cell 25 embedded stream output",
        "cumulative_net_reward": round(case1_rollout["dqn_net_reward_journal"].sum(), 6),
        "cumulative_failure_cost": round(case1_rollout["dqn_fail_cost"].sum(), 6),
        "cumulative_pm_cost": round(case1_rollout["dqn_pm_cost"].sum(), 6),
        "maintenance_count": int(case1_rollout["dqn_maintenance_applied"].sum()),
        "mean_hi": round(case1_rollout["dqn_hi_mean"].mean(), 6),
        "safety_score": float(ablations["case1"].loc[ablations["case1"]["variant"].isin(["GSL-DQN (full)"]), "safety_score"].iloc[0]),
        "valid_action_violation_count": None,
        "valid_action_violation_rate": None,
        "ledger_reconstruction_error": None,
        "mask_reason_coverage": None,
        "governance_profile_used": "historical_notebook_default",
        "seed": 42,
        "notes": "Derived from embedded Case 1 rollout table, not newly re-executed.",
    }
    case1_none = {
        "case": "Case 1",
        "method": "No-maint baseline",
        "status": "historical_notebook_output",
        "source": "Notebook cell 25 embedded stream output",
        "cumulative_net_reward": round(case1_rollout["none_net_reward_journal"].sum(), 6),
        "cumulative_failure_cost": round(case1_rollout["none_fail_cost"].sum(), 6),
        "cumulative_pm_cost": round(case1_rollout["none_pm_cost"].sum(), 6),
        "maintenance_count": 0,
        "mean_hi": round(case1_rollout["none_hi_mean"].mean(), 6),
        "safety_score": None,
        "valid_action_violation_count": None,
        "valid_action_violation_rate": None,
        "ledger_reconstruction_error": None,
        "mask_reason_coverage": None,
        "governance_profile_used": "none",
        "seed": 42,
        "notes": "Baseline series embedded in Case 1 notebook output table.",
    }
    case2_row = {
        "case": "Case 2",
        "method": "GSL-DQN (QMIX-based)",
        "status": "historical_notebook_output",
        "source": "Notebook cell 27 embedded stream output",
        "cumulative_net_reward": round(case2_rollout["net_reward_journal"].sum(), 6),
        "cumulative_failure_cost": round(case2_rollout["fail_cost"].sum(), 6),
        "cumulative_pm_cost": round(case2_rollout["pm_cost"].sum(), 6),
        "maintenance_count": int(case2_rollout["maintenance_applied"].sum()),
        "mean_hi": round(case2_rollout["hi_mean"].mean(), 6),
        "safety_score": float(ablations["case2"].loc[ablations["case2"]["variant"].isin(["GSL-DQN (full)"]), "safety_score"].iloc[0]),
        "valid_action_violation_count": None,
        "valid_action_violation_rate": None,
        "ledger_reconstruction_error": None,
        "mask_reason_coverage": None,
        "governance_profile_used": "historical_notebook_default",
        "seed": 42,
        "notes": "Derived from embedded multi-aircraft Case 2 rollout table, not newly re-executed.",
    }
    case2_none_row = {
        "case": "Case 2",
        "method": "No-maint baseline",
        "status": "historical_notebook_output",
        "source": "Notebook cell 29 embedded stream output",
        "cumulative_net_reward": round(case2_none["net_reward_journal"].sum(), 6),
        "cumulative_failure_cost": round(case2_none["fail_cost"].sum(), 6),
        "cumulative_pm_cost": round(case2_none["pm_cost"].sum(), 6),
        "maintenance_count": int(case2_none["maintenance_applied"].sum()),
        "mean_hi": round(case2_none["hi_mean"].mean(), 6),
        "safety_score": None,
        "valid_action_violation_count": None,
        "valid_action_violation_rate": None,
        "ledger_reconstruction_error": None,
        "mask_reason_coverage": None,
        "governance_profile_used": "none",
        "seed": 42,
        "notes": "Baseline series embedded in Case 2 notebook output table.",
    }
    return [case1_row, case1_none, case2_row, case2_none_row]


def environment_info_text() -> str:
    versions = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cwd": str(CODE_DIR),
        "notebook": str(NOTEBOOK_PATH),
        "data_root": str(DATA_ROOT),
        "runtime_paths": json.dumps(runtime_paths(), ensure_ascii=False),
    }
    return "\n".join(f"{key}: {value}" for key, value in versions.items())


def generate_figure_inventory() -> str:
    summary = summarize_notebook()
    lines = [
        "# Figure Inventory",
        "",
        f"- Notebook: `{NOTEBOOK_PATH.name}`",
        f"- Saved figure entries discovered in embedded outputs: {len(summary['saved_paths'])}",
        "",
        "| Cell | Heading | Historical Path | Classification |",
        "| --- | --- | --- | --- |",
    ]
    for item in summary["saved_paths"]:
        lines.append(
            f"| {item['cell_index']} | {item['heading'].replace('|', '/')} | {item['historical_path'].replace('|', '/')} | {item['source_type']} |"
        )
    return "\n".join(lines)


def generate_run_log(timestamp: str, mode: str, dependency_items: list[DependencyItem], smoke_error: dict[str, str]) -> str:
    blocked_items = [item for item in dependency_items if not item.exists_at_historical_path]
    lines = [
        "# Reproduction Run Log",
        "",
        f"- Timestamp: `{timestamp}`",
        f"- Mode: `{mode}`",
        f"- Notebook: `{NOTEBOOK_PATH}`",
        f"- Code directory snapshot: single notebook plus new predictive-loop scaffolding.",
        f"- Missing dependency count: `{len(blocked_items)}`",
        "",
        "## Primary Smoke Command",
        f"- `{smoke_error['command']}`",
        f"- Return code: `{smoke_error['returncode']}`",
        "",
        "## Compatibility Preparation",
        "```json",
        smoke_error.get("compat_preparation", "{}"),
        "```",
        "",
        "## Observed Failure",
        "```text",
        smoke_error["error_text"][:4000],
        "```",
    ]
    return "\n".join(lines)


def generate_blocker_report(timestamp: str, dependency_items: list[DependencyItem], smoke_error: dict[str, str]) -> str:
    lines = [
        "# BLOCKER REPORT",
        "",
        f"- Timestamp: `{timestamp}`",
        f"- Exact command: `{smoke_error['command']}`",
        f"- Exact error: `{extract_error_line(smoke_error['error_text'])}`",
        "",
        "## Primary Failure Trace",
        "```text",
        smoke_error["error_text"][:8000],
        "```",
        "",
        "## Compatibility Preparation",
        "```json",
        smoke_error.get("compat_preparation", "{}"),
        "```",
        "",
        "## Structured Diagnosis",
    ]
    for item in dependency_items:
        status = "present" if item.exists_at_historical_path else "missing"
        lines.extend(
            [
                f"### {item.case} - {item.expected_name}",
                f"- Category: `{item.category}`",
                f"- Historical path status: `{status}`",
                f"- Missing package/file: `{item.expected_name}`" if not item.exists_at_historical_path else f"- Historical path resolved: `{item.expected_name}`",
                f"- Proposed fix: {item.notes}",
                f"- Classification: `data-level`" if item.category in {"data", "weights"} else f"- Classification: `code-level`",
            ]
        )
        if item.matched_paths:
            lines.append("- Closest matches under `<DATA_ROOT>`:")
            for matched in item.matched_paths[:5]:
                lines.append(f"  - `{matched}`")
        lines.append("")
    return "\n".join(lines)


def data_index_rows() -> list[dict[str, Any]]:
    items = expected_dependencies()
    rows: list[dict[str, Any]] = []
    for item in items:
        if item.matched_paths:
            for matched in item.matched_paths:
                path = Path(matched)
                rows.append(
                    {
                        "file_path": str(path),
                        "file_type": path.suffix.lower().lstrip("."),
                        "size_bytes": path.stat().st_size if path.exists() else None,
                        "modified_time": datetime.fromtimestamp(path.stat().st_mtime).isoformat() if path.exists() else None,
                        "inferred_role": infer_role(item.expected_name),
                        "case_usage": item.case,
                        "contains_hi": int("hi" in item.expected_name.lower() or "rul" in item.expected_name.lower()),
                        "contains_rul": int("rul" in item.expected_name.lower()),
                        "contains_ledger": int("ledger" in item.expected_name.lower()),
                        "contains_actions": int("action" in item.expected_name.lower()),
                        "contains_rewards": int("reward" in item.expected_name.lower()),
                        "contains_raw_sensor_data": int("flight_data" in item.expected_name.lower() or "teps" in item.expected_name.lower()),
                        "exists": True,
                        "match_type": "approximate" if path.name != item.expected_name else "exact",
                        "notes": item.notes,
                    }
                )
        else:
            rows.append(
                {
                    "file_path": item.expected_name,
                    "file_type": Path(item.expected_name).suffix.lower().lstrip("."),
                    "size_bytes": None,
                    "modified_time": None,
                    "inferred_role": infer_role(item.expected_name),
                    "case_usage": item.case,
                    "contains_hi": int("hi" in item.expected_name.lower() or "rul" in item.expected_name.lower()),
                    "contains_rul": int("rul" in item.expected_name.lower()),
                    "contains_ledger": int("ledger" in item.expected_name.lower()),
                    "contains_actions": int("action" in item.expected_name.lower()),
                    "contains_rewards": int("reward" in item.expected_name.lower()),
                    "contains_raw_sensor_data": int("flight_data" in item.expected_name.lower() or "teps" in item.expected_name.lower()),
                    "exists": False,
                    "match_type": "missing",
                    "notes": item.notes,
                }
            )
    return rows


def infer_role(name: str) -> str:
    lower = name.lower()
    if "train" in lower:
        return "train"
    if "test" in lower:
        return "test"
    if "val" in lower:
        return "validation"
    if "weight" in lower or lower.endswith(".h5"):
        return "saved model"
    if lower.endswith(".png") or lower.endswith(".pdf"):
        return "figure"
    if "hi_repo" in lower or "flight_data" in lower or "teps" in lower:
        return "raw/processed data"
    return "unknown"


def generate_project_map() -> str:
    summary = summarize_notebook()
    dependency_items = expected_dependencies()
    lines = [
        "# Predictive Loop Project Map",
        "",
        "## Project Shape",
        f"- Code directory contains one original research notebook: `{NOTEBOOK_PATH.name}`.",
        "- The new predictive-loop files added in this task wrap, audit, and document the notebook without rewriting its research logic.",
        f"- Notebook scale: {summary['cell_count']} cells, {summary['code_cell_count']} code cells, {summary['markdown_cell_count']} markdown cells.",
        "",
        "## Main Executable Files",
        f"- `{NOTEBOOK_PATH.name}`: original unified research notebook containing HI backbone, environments, agents, baselines, governance logic, ablations, and plotting.",
        "- `run_reproduce_current.py`: smoke-level reproducibility entry point that records environment state, scans dependencies, and generates blocker-aware outputs.",
        "- `run_predictive_loop_smoke.py`: thin smoke wrapper around the reproducibility entry point.",
        "- `run_predictive_loop_full.py`: full wrapper that keeps the same reporting contract but requests the full mode.",
        "- `evaluate_predictive_loop.py`: static-analysis and artifact generation script for project mapping, leakage audit, benchmark tables, and paper-facing summaries.",
        "- `tests/test_predictive_loop_contracts.py`: contract tests for the new predictive-loop scaffolding.",
        "",
        "## Main Data Dependencies",
    ]
    for item in dependency_items:
        status = "missing at historical path" if not item.exists_at_historical_path else "present at historical path"
        match_note = ", ".join(item.matched_paths[:2]) if item.matched_paths else "no nearby match under <DATA_ROOT>"
        lines.append(f"- {item.case}: `{item.expected_name}` ({item.category}, {status}; search result: {match_note})")
    lines.extend(
        [
            "",
            "## Main Functions and Classes",
            f"- High-value classes discovered: {', '.join(summary['classes'][:20])} ...",
            f"- High-value functions discovered: {', '.join(summary['functions'][:25])} ...",
            "- Case 1 environment stack centers on `PlantMaintenanceEnvV4`, `PlantMaintenanceEnvV3`, `MultiPlantMaintenanceEnvCTDE`, `GlobalState`, and CTDE wrappers.",
            "- Case 2 environment stack centers on `PlantMaintenanceEnvV3`, `MultiProfileFleetEnv`, `MAPPOPolicy`, `IQLPolicy`, `CTDEPolicy`, and data split helpers.",
            "- Governance and audit stack centers on `GovernanceRaw`, `GovernanceValidated`, `GovernanceNormalized`, `FeasibilityResult`, `LedgerStep`, and `AuditRecord`.",
            "- Agent stack centers on `DQNAgent`, `DuelingDQN`, `LedgerAlignedDuelingDQN`, `GovernanceConditionedAgent`, `QMIXMixer`, `VDNMixer`, and actor-critic baselines.",
            "",
            "## Existing Result Files",
            "- No standalone result files were present in the original code directory; results are embedded inside the notebook outputs and historical saved-path strings.",
            "- Embedded historical outputs include Case 1 and Case 2 rollout tables, dynamic governance summaries, proxy ablation tables, and many saved figure paths under the original author's desktop.",
            "",
            "## Existing Figures",
        ]
    )
    for entry in summary["saved_paths"][:25]:
        lines.append(
            f"- Cell {entry['cell_index']}: `{Path(entry['historical_path']).name}` ({entry['source_type']}) from heading `{entry['heading']}`."
        )
    lines.extend(
        [
            "",
            "## Real vs Demo vs Proxy",
            "- Real historical rollout evidence: Case 1 and Case 2 rollout tables (cells 25, 27, 29), baseline completeness (cell 72), and many `block32_*` / `baseline_*` saved figures.",
            "- Proxy evidence: framework ablation tables and interpretation in cell 168 explicitly describe several baselines as measured proxies rather than exact component removals.",
            "- Illustrative/demo evidence: `case2_hi_ledger_relationship_demo.png` and narrative example cells are explicitly illustrative, not core benchmark evidence.",
            "",
            "## Fragile or Duplicated Blocks",
            "- The notebook depends on run-order state across 300+ cells and contains multiple re-import/bootstrap blocks.",
            "- Cell 7 hard-codes `<LOCAL_PATH>` paths and creates package markers on disk, which is fragile and non-portable.",
            "- Cell 106 still exposes a stub `main()` path, so notebook execution does not naturally converge to a single reproducible command.",
            "- Cell 166 reuses cached episode-level benchmark logs and can render plots from cached state rather than a fresh rerun.",
            "",
            "## Possible Leakage Risks",
            "- Case 2 explicitly loads `train_pairs_sample_split_*` artifacts, which indicates sample-level splitting and likely violates the required asset/sequence-level separation.",
            "- Case 1 split provenance is not explicit in the notebook output, so trajectory-level separation is not yet verified.",
            "- Several figures are generated from cached block state or embedded notebook outputs rather than freshly exported metrics files.",
            "- Hard-coded historical paths make it easy to mix current and old artifacts without a clean provenance boundary.",
            "- The notebook's own contract tests fail in cell 305, meaning key governance and ledger objects are not guaranteed to be in scope when evidence is generated.",
        ]
    )
    return "\n".join(lines)


def generate_leakage_audit() -> str:
    dependency_items = expected_dependencies()
    missing_case1 = [item for item in dependency_items if item.case == "Case 1" and not item.exists_at_historical_path]
    missing_case2 = [item for item in dependency_items if item.case == "Case 2" and not item.exists_at_historical_path]
    robustness = extract_robustness_summary()
    lines = [
        "# Leakage Audit Report",
        "",
        "## Scope",
        "- Audit basis: static notebook inspection, embedded historical outputs, and targeted file search under `<DATA_ROOT>`.",
        "- Audit limitation: the project is not currently self-contained, so no fresh end-to-end reproduction could be completed before this report.",
        "",
        "## Findings",
        "1. Case 2 split protocol is a material leakage risk.",
        "   The notebook loads `train_pairs_sample_split_*`, `val_pairs_sample_split_*`, and `test_pairs_sample_split_*` artifacts in cell 102. That naming indicates sample-level stratified splitting rather than aircraft-level or sequence-level splitting.",
        "2. Case 1 split protocol is not auditable from the current on-disk project state.",
        "   The original notebook references `teps.h5` and external preprocessing code, but the referenced data and modules are missing from the current environment.",
        "3. Figure provenance is mixed.",
        "   Cell 166 explicitly reports that it is reusing cached episode-level benchmark logs before rendering Block 4-10 outputs.",
        "4. Claim-evidence execution is not clean.",
        "   Cell 115 reports a broadcasting error inside the claim-to-evidence pipeline.",
        "5. Notebook contract coverage is incomplete.",
        "   Cell 305 reports missing governance chain scope and a failed DoD checklist.",
        "",
        "## Evidence Pointers",
        "- Case 2 sample-level split loader: notebook cell 102.",
        "- Cached plot replay: notebook cell 166 output (`reusing cached episode-level benchmark logs`).",
        "- Claim-evidence execution error: notebook cell 115 output.",
        "- Embedded robustness note: cell 150 reports mean/std across seeds {mean:.3f} +/- {std:.3f} for seeds {seeds}.".format(
            mean=robustness["mean"],
            std=robustness["std"],
            seeds=robustness["seeds"],
        ),
        "",
        "## Missing Dependencies Blocking Stronger Audit",
        f"- Case 1 missing items: {len(missing_case1)}",
        f"- Case 2 missing items: {len(missing_case2)}",
        "",
        "## Recommended Minimum Fixes",
        "1. Replace Case 2 sample-level split artifacts with asset-level or trajectory-level splits and export split manifests.",
        "2. Externalize the historical Case 1 and Case 2 dependency roots into config instead of notebook cell state.",
        "3. Require every figure to declare its input CSV/JSON artifacts and reject cached notebook-only render paths during evaluation.",
        "4. Move notebook contract checks into standalone tests that run before any plot generation.",
        "",
        "## Conclusion",
        "Current evidence is sufficient to preserve historical notebook outputs, but not sufficient to claim a fresh leakage-controlled reproduction. Case 2 should be treated as leakage-risky until its split artifacts are rebuilt at aircraft or sequence level, and Case 1 should be treated as unverified because its referenced preprocessing/data assets are absent.",
    ]
    return "\n".join(lines)


def generate_predictive_loop_design() -> str:
    lines = [
        "# Predictive Loop Engineering for Predictive Maintenance",
        "",
        "## Closed-Loop Flow",
        "```mermaid",
        "flowchart TD",
        "    A[Observation and Context] --> B[Health Prediction Loop]",
        "    B --> C[Action Feasibility Loop]",
        "    C --> D[Governance Loop]",
        "    D --> E[RL Decision Loop]",
        "    E --> F[Environment Feedback Loop]",
        "    F --> G[Evaluation Loop]",
        "    G --> H{Targets Met?}",
        "    H -- Yes --> I[Archive Evidence and Stop]",
        "    H -- No --> J[Agent Repair Loop]",
        "    J --> B",
        "```",
        "",
        "## Loop Table",
        "",
        "| Loop | Inputs | Process | Outputs | Failure Mode | Verification |",
        "| --- | --- | --- | --- | --- | --- |",
        "| Health Prediction | raw observations, frozen HI backbone, historical degradations | extract HI/RUL, estimate trend, identify trigger regions | HI, RUL, trigger flags, uncertainty notes | missing pretrained weights or data drift | check HI/RUL ranges and backbone availability |",
        "| Action Feasibility | HI, cooldowns, spares, crew, budget, thresholds | compute valid action set and reasons | valid action mask, mask reasons | invalid set empty or out of range | assert masks align with action space and reasons are populated |",
        "| Governance | natural language intent, profiles, safety rules | validate schema, clip ranges, normalize, vectorize | governance config, rule status, governance vector | unsupported fields or unsafe weights | clip-range tests and config hash logging |",
        "| RL Decision | observation, governance vector, valid action mask | produce head-wise Q values, aggregate, apply mask, choose action | chosen action, Q explanations | action chosen outside valid set | masked argmax and violation-rate checks |",
        "| Environment Feedback | action, env state, process model | apply maintenance effect, update resources, compute ledger | next state, downtime, ledger decomposition | ledger keys missing or non-finite | ledger reconstruction checks and info contract tests |",
        "| Evaluation | rollout records, figures, metrics, seeds | aggregate results, compare baselines, render plots, map evidence to claims | tables, plots, audit vignettes, claim map | cached figures or hard-coded numbers | require source CSV/JSON references for every figure |",
        "| Agent Repair | failed metrics, blocker reports, failed tests | diagnose, patch minimally, rerun only impacted loops | improved artifacts, updated blocker state | patch changes research logic silently | diff review, smoke rerun, explicit change log |",
        "",
        "## Code Mapping",
        "- Health Prediction Loop: `SystemModel`, `VAEConvInterpretable`, `HiSystemAndRul`, `PreProcessData`, `_compute_rul`, `_extract_hi_sequence`.",
        "- Action Feasibility Loop: `PlantMaintenanceEnvV3`, `PlantMaintenanceEnvV4`, `MultiPlantMaintenanceEnvCTDE`, `FeasibilityResult`, `_compute_feasibility_reasons`, `_get_valid_actions_at_step`.",
        "- Governance Loop: `GovernanceRaw`, `GovernanceValidated`, `GovernanceNormalized`, `GovernanceMode`, `_build_governance_from_intent`, `_coerce_governance_config`, `_safe_governance_compile`.",
        "- RL Decision Loop: `DQNAgent`, `DuelingDQN`, `LedgerAlignedDuelingDQN`, `GovernanceConditionedAgent`, `QMIXMixer`, `VDNMixer`, `_mask_logits_numpy`, `_policy_value`.",
        "- Environment Feedback Loop: `PlantMaintenanceEnvV3.step`, `PlantMaintenanceEnvV4.step`, `MultiProfileFleetEnv`, `_apply_maintenance_effect`, `LedgerStep`.",
        "- Evaluation Loop: `_eval_case1_agent`, `_eval_case2_policy`, `_compute_trajectory_level_metrics`, plot cells 31-300, `output_plot_coverage`.",
        "- Agent Repair Loop: `run_reproduce_current.py`, `evaluate_predictive_loop.py`, `tests/test_predictive_loop_contracts.py`, `BLOCKER_REPORT.md`.",
        "",
        "## Claim to Executable Evidence",
        "- Claim: Frozen HI backbone is the single source of health truth.",
        "  Evidence: notebook cells 11-13, project map, leakage audit, and future smoke metrics once external dependencies are restored.",
        "- Claim: Governance is compiled, clipped, and auditable before action selection.",
        "  Evidence: governance classes in cell 6, governance loop mapping, and contract tests for weight clipping.",
        "- Claim: Feasibility shielding prevents invalid actions.",
        "  Evidence: feasibility classes/functions plus contract tests and future valid-action trace exports.",
        "- Claim: Ledger-aligned decomposition explains scalar reward.",
        "  Evidence: ledger helpers, cell 152 audit vignette, and reconstruction checks in the test suite.",
        "- Claim: Cross-case methodology is unified.",
        "  Evidence: universal environment factory in cell 160, cross-case sections in the notebook, and figure manifest classification.",
        "",
        "## Stop Condition",
        "- Backup exists and is documented.",
        "- Static project map, data index, leakage audit, and predictive-loop design doc exist.",
        "- Smoke reproducibility command either runs both cases or writes a precise blocker report.",
        "- Benchmark tables, figure manifest, and claim-evidence matrix are generated with honest provenance labels.",
        "- Contract tests pass where the environment is available, and skipped or failing checks are explicitly documented rather than hidden.",
    ]
    return "\n".join(lines)


def generate_case_benchmark_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ablations = extract_ablation_tables()
    tables = extract_case_rollout_tables()
    phase_tables = extract_governance_phase_tables()
    case1 = ablations["case1"].copy()
    case1["case"] = "Case 1"
    case1["provenance"] = "historical_notebook_output"
    case2 = ablations["case2"].copy()
    case2["case"] = "Case 2"
    case2["provenance"] = "historical_notebook_output"
    case1_no_maint = pd.DataFrame(
        [
            {
                "variant": "No-maint baseline",
                "source_algo": "Notebook cell 25 baseline columns",
                "return_value": tables["case1_rollout"]["none_net_reward_journal"].sum(),
                "return_index": None,
                "mean_hi": tables["case1_rollout"]["none_hi_mean"].mean(),
                "fail_cost": tables["case1_rollout"]["none_fail_cost"].sum(),
                "pm_cost": tables["case1_rollout"]["none_pm_cost"].sum(),
                "maint_count": 0,
                "safety_score": None,
                "case": "Case 1",
                "provenance": "historical_notebook_output",
            }
        ]
    )
    case2_no_maint = pd.DataFrame(
        [
            {
                "variant": "No-maint baseline",
                "source_algo": "Notebook cell 29",
                "return_value": tables["case2_no_maint"]["net_reward_journal"].sum(),
                "return_index": None,
                "mean_hi": tables["case2_no_maint"]["hi_mean"].mean(),
                "fail_cost": tables["case2_no_maint"]["fail_cost"].sum(),
                "pm_cost": tables["case2_no_maint"]["pm_cost"].sum(),
                "maint_count": tables["case2_no_maint"]["maintenance_applied"].sum(),
                "safety_score": None,
                "case": "Case 2",
                "provenance": "historical_notebook_output",
            }
        ]
    )
    case1_benchmark = pd.concat([case1, case1_no_maint], ignore_index=True)
    case2_benchmark = pd.concat([case2, case2_no_maint], ignore_index=True)
    ablation = pd.concat([case1, case2], ignore_index=True)
    governance_rows = []
    for case_name, frame in phase_tables.items():
        for _, row in frame.iterrows():
            governance_rows.append(
                {
                    "case": row["Case"],
                    "profile": "dynamic_multi_round",
                    "phase": row["Phase"],
                    "mean_reward": row["mean_reward"],
                    "mean_fail_cost": row["mean_fail_cost"],
                    "maintenance_rate": row["maintenance_rate"],
                    "w_profit": row["w_profit"],
                    "w_fail": row["w_fail"],
                    "w_maint": row["w_maint"],
                    "w_hi": row["w_hi"],
                    "status": "historical_notebook_output",
                }
            )
    governance_rows.extend(
        [
            {
                "case": "Case 1",
                "profile": "conservative",
                "phase": "not_reproduced",
                "mean_reward": None,
                "mean_fail_cost": None,
                "maintenance_rate": None,
                "w_profit": 0.85,
                "w_fail": 1.5,
                "w_maint": 1.1,
                "w_hi": 1.2,
                "status": "planned_only",
            },
            {
                "case": "Case 1",
                "profile": "balanced",
                "phase": "not_reproduced",
                "mean_reward": None,
                "mean_fail_cost": None,
                "maintenance_rate": None,
                "w_profit": 1.0,
                "w_fail": 1.0,
                "w_maint": 1.0,
                "w_hi": 1.0,
                "status": "planned_only",
            },
            {
                "case": "Case 1",
                "profile": "aggressive",
                "phase": "not_reproduced",
                "mean_reward": None,
                "mean_fail_cost": None,
                "maintenance_rate": None,
                "w_profit": 1.2,
                "w_fail": 0.8,
                "w_maint": 0.8,
                "w_hi": 0.7,
                "status": "planned_only",
            },
        ]
    )
    governance = pd.DataFrame(governance_rows)
    return case1_benchmark, case2_benchmark, ablation, governance


def generate_figure_manifest() -> str:
    summary = summarize_notebook()
    required_types = load_config()["paper_outputs"]["required_figure_types"]
    lines = [
        "# Figure Manifest",
        "",
        "## Historical Notebook Figure Entries",
        "",
        "| Figure Type | Source Function/Cell | Input CSV/JSON | Historical Output Path | Claim Supported | Classification |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    mapped_any = set()
    for entry in summary["saved_paths"]:
        filename = Path(entry["historical_path"]).name.lower()
        figure_type = guess_figure_type(filename, entry["heading"])
        if figure_type:
            mapped_any.add(figure_type)
            lines.append(
                f"| {figure_type} | Cell {entry['cell_index']} / {entry['heading'].replace('|', '/')} | `outputs/predictive_loop/.../metrics_current.csv` or notebook-embedded tables | `{entry['historical_path']}` | {claim_for_figure_type(figure_type)} | {entry['source_type']} |"
            )
    for figure_type in required_types:
        if figure_type not in mapped_any:
            lines.append(
                f"| {figure_type} | Planned via `evaluate_predictive_loop.py` | `outputs/predictive_loop/.../metrics_current.csv` | `pending fresh export` | {claim_for_figure_type(figure_type)} | pending |"
            )
    return "\n".join(lines)


def guess_figure_type(filename: str, heading: str) -> str | None:
    haystack = f"{filename} {heading}".lower()
    ordered_rules = [
        ("audit vignette window", ["auditable_consistency", "valid_action_trace", "policy_vs_hi"]),
        ("mask reason stacked plot", ["mask_reason", "timeline_reasons"]),
        ("ledger reconstruction plot", ["ledger_fidelity", "ledger_waterfall", "hi_ledger", "ledger_dotplot"]),
        ("governance sensitivity matrix", ["governance_comparison", "governance_dashboard", "fig_d", "dynamic_governance"]),
        ("cross-case invariant diagram", ["cross_case", "domain_invariant", "comparison_dashboard"]),
        ("hi/action timeline", ["rollout_main", "timeline", "liquid_agent_timeline"]),
        ("case 1 benchmark comparison", ["baseline_case1", "figure b", "multi_factory", "cross_plant"]),
        ("case 2 benchmark comparison", ["baseline_case2", "figure c", "scaling_curve", "pareto", "tail_risk"]),
    ]
    for figure_type, tokens in ordered_rules:
        if any(token in haystack for token in tokens):
            return figure_type
    return None


def claim_for_figure_type(figure_type: str) -> str:
    claims = {
        "case 1 benchmark comparison": "Case 1 multi-plant coordination advantage",
        "case 2 benchmark comparison": "Case 2 fleet-scale coordination advantage",
        "hi/action timeline": "HI is the operative health signal for maintenance timing",
        "mask reason stacked plot": "Feasibility shielding explains why actions are disallowed",
        "ledger reconstruction plot": "Ledger terms explain scalar reward",
        "governance sensitivity matrix": "Governance profiles materially change outcomes",
        "cross-case invariant diagram": "One methodology spans both cases",
        "audit vignette window": "Decision chains remain auditable step by step",
    }
    return claims.get(figure_type, "Claim mapping pending")


def generate_claim_evidence_matrix() -> str:
    lines = [
        "# Claim Evidence Matrix",
        "",
        "| Claim | Historical Evidence | Fresh Reproduction Status | Strength Recommendation |",
        "| --- | --- | --- | --- |",
        "| Frozen HI backbone is the only health truth source. | Cells 11-13 define/load HI backbone and preprocessing. | Blocked: external modules and `teps.h5` missing. | Keep claim, but label as historical notebook evidence until rerun. |",
        "| Governance compiler validates and clips profiles before control. | Governance classes in cell 6 and Block 4 cells. | Partial: clipping is now tested in standalone scaffolding, but notebook rerun is blocked. | Keep method claim, weaken freshness claim. |",
        "| Feasibility shield prevents invalid actions. | Audit-related cells 115 and 152, plus figure A2 path outputs. | Partial: standalone masking contracts exist; no fresh env replay yet. | Keep mechanism claim, weaken quantitative compliance claim. |",
        "| Ledger-aligned value decomposition improves performance and interpretability. | Cell 168 proxy tables and many ledger plots. | Historical only. | Keep qualitative claim, phrase quantitative gains as historical notebook outputs. |",
        "| Dynamic multi-round governance is best. | Cell 166 warns multi-shot is not top by real final return or governance score. | Historical output contradicts a strong superiority claim. | Weaken this claim; present as exploratory, not dominant. |",
        "| Cross-case invariants hold across Case 1 and Case 2. | Universal factory in cell 160 and cross-case figure outputs. | Structural evidence only; fresh two-case rerun blocked. | Keep architectural claim, weaken empirical generalization claim. |",
    ]
    return "\n".join(lines)


def generate_paper_results_summary() -> str:
    robustness = extract_robustness_summary()
    lines = [
        "# Paper Results Summary",
        "",
        "## Executive Summary",
        "- The original project is a single executed notebook with rich embedded outputs but missing external code and data dependencies.",
        "- Historical notebook evidence supports the existence of Case 1, Case 2, governance, ablation, and figure-generation logic.",
        "- A fresh reproducibility run is currently blocked before Case 1 bootstrap because the hard-coded historical dependency roots are absent.",
        "- Leakage risk is non-trivial for Case 2 because the notebook explicitly loads sample-level split artifacts.",
        "- Dynamic multi-round governance should not be overclaimed: the notebook itself warns that the multi-shot mode is not top by final return or governance score.",
        "",
        "## Historical Notebook Metrics",
        f"- Robustness cell reports mean={robustness['mean']:.3f}, std={robustness['std']:.3f}, seeds={robustness['seeds']}.",
        "- Framework ablation tables are available as historical notebook outputs and are preserved in the generated CSV summaries.",
        "",
        "## LaTeX-Ready Paragraphs",
        "",
        "### Predictive Loop Engineering Setup",
        "We organize the maintenance workflow as a closed-loop engineering system in which a frozen HI backbone first converts observations into health evidence, a feasibility shield constrains actions using cooldown, capacity, and governance rules, and a governance-conditioned value function selects actions whose scalar reward remains reconstructable from ledger terms. This framing preserves the GSL-DQN method while making each control stage explicitly auditable and scriptable.",
        "",
        "### Reproducibility and Leakage Control",
        "All predictive-loop artifacts are now routed through a timestamped output directory with environment capture, dependency scans, and blocker-aware logs. However, the present code snapshot is not yet self-contained because the notebook references external data and modules through hard-coded historical paths, and the Case 2 pipeline still exposes sample-level split artifacts that should be replaced by aircraft-level or trajectory-level partitions before strong generalization claims are made.",
        "",
        "### Governance Sensitivity",
        "The notebook contains embedded historical summaries for dynamic multi-round governance across profit, cost, safety, and recovery phases, showing that governance weights shift meaningfully with operational context. These results are best presented as historical notebook evidence rather than fresh rerun evidence until the external dependencies are restored and the profiles can be re-executed from the new predictive-loop wrappers.",
        "",
        "### Audit Vignette",
        "An auditable vignette should report, for each selected decision step, the HI or RUL state, the valid action set, the chosen action, the mask reason, and the ledger decomposition of reward. The current notebook already prints a Case 1 example window, which is preserved in the generated audit vignette file; the next reproducibility milestone is to export the same structure for both cases directly from standalone evaluation scripts instead of notebook-only outputs.",
        "",
        "### Limitations",
        "The present evidence package is conservative by design. It preserves and catalogs historical notebook outputs, but it does not claim a fresh full rerun because the required external modules, weights, and raw datasets are incomplete in the current environment. Dynamic-governance superiority should therefore be framed as exploratory, and Case 2 leakage control should be treated as unresolved until split regeneration is complete.",
    ]
    return "\n".join(lines)


def generate_case2_audit_vignette() -> str:
    table = extract_case_rollout_tables()["case2_rollout"].head(12)
    lines = [
        "# Audit Vignette Case 2",
        "",
        "## Provenance",
        "- Source: notebook cell 27 embedded historical rollout table.",
        "- Limitation: this is a rollout slice, not a full fresh audit export with mask reasons and Q-values.",
        "",
        table.to_markdown(index=False),
        "",
        "## Interpretation",
        "- The historical slice shows aircraft-level maintenance interventions and large logistics swings, which is enough to illustrate the fleet-level closed-loop structure.",
        "- A proper fresh audit vignette still requires a reproducible export of valid action sets, mask reasons, and chosen-action explanations from the standalone evaluation wrapper.",
    ]
    return "\n".join(lines)


def generate_case1_audit_vignette() -> str:
    text = extract_case1_audit_text()
    return "\n".join(
        [
            "# Audit Vignette Case 1",
            "",
            "## Provenance",
            "- Source: notebook cell 152 embedded historical audit output.",
            "- Status: historical notebook output, not a newly reproduced run.",
            "",
            "```text",
            text,
            "```",
        ]
    )


def generate_all_static_artifacts(run_dir: Path | None = None) -> dict[str, Path]:
    artifacts: dict[str, Path] = {}
    case1_benchmark, case2_benchmark, ablation, governance = generate_case_benchmark_tables()
    write_text(CODE_DIR / "predictive_loop_project_map.md", generate_project_map())
    artifacts["project_map"] = CODE_DIR / "predictive_loop_project_map.md"
    write_text(CODE_DIR / "PREDICTIVE_LOOP_ENGINEERING_FOR_PDM.md", generate_predictive_loop_design())
    artifacts["predictive_loop_design"] = CODE_DIR / "PREDICTIVE_LOOP_ENGINEERING_FOR_PDM.md"
    write_csv(CODE_DIR / "data_index_predictive_loop.csv", data_index_rows())
    artifacts["data_index"] = CODE_DIR / "data_index_predictive_loop.csv"
    write_text(CODE_DIR / "leakage_audit_report.md", generate_leakage_audit())
    artifacts["leakage_audit"] = CODE_DIR / "leakage_audit_report.md"
    write_text(CODE_DIR / "paper_results_summary.md", generate_paper_results_summary())
    artifacts["paper_results_summary"] = CODE_DIR / "paper_results_summary.md"
    write_text(CODE_DIR / "claim_evidence_matrix.md", generate_claim_evidence_matrix())
    artifacts["claim_evidence_matrix"] = CODE_DIR / "claim_evidence_matrix.md"
    write_text(CODE_DIR / "figure_manifest.md", generate_figure_manifest())
    artifacts["figure_manifest"] = CODE_DIR / "figure_manifest.md"
    case1_benchmark.to_csv(CODE_DIR / "table_case1_benchmark.csv", index=False)
    artifacts["table_case1_benchmark"] = CODE_DIR / "table_case1_benchmark.csv"
    case2_benchmark.to_csv(CODE_DIR / "table_case2_benchmark.csv", index=False)
    artifacts["table_case2_benchmark"] = CODE_DIR / "table_case2_benchmark.csv"
    ablation.to_csv(CODE_DIR / "table_ablation.csv", index=False)
    artifacts["table_ablation"] = CODE_DIR / "table_ablation.csv"
    governance.to_csv(CODE_DIR / "table_governance_sensitivity.csv", index=False)
    artifacts["table_governance_sensitivity"] = CODE_DIR / "table_governance_sensitivity.csv"
    write_text(CODE_DIR / "audit_vignette_case1.md", generate_case1_audit_vignette())
    artifacts["audit_vignette_case1"] = CODE_DIR / "audit_vignette_case1.md"
    write_text(CODE_DIR / "audit_vignette_case2.md", generate_case2_audit_vignette())
    artifacts["audit_vignette_case2"] = CODE_DIR / "audit_vignette_case2.md"
    if run_dir is not None:
        write_text(run_dir / "figure_inventory.md", generate_figure_inventory())
        artifacts["figure_inventory"] = run_dir / "figure_inventory.md"
    return artifacts


def required_outputs_nonempty() -> list[tuple[Path, bool]]:
    return [(path, path.exists() and path.stat().st_size > 0) for path in REQUIRED_OUTPUT_FILES]


def build_runtime_exception_note(exc: Exception) -> str:
    return "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))


def extract_error_line(error_text: str) -> str:
    for line in reversed([line.strip() for line in error_text.splitlines() if line.strip()]):
        if "error" in line.lower() or "exception" in line.lower():
            return line
    lines = [line.strip() for line in error_text.splitlines() if line.strip()]
    return lines[-1] if lines else "Unknown error"


def clean_table_frame(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    drop_cols = [col for col in frame.columns if str(col).startswith("Unnamed:")]
    if drop_cols:
        frame = frame.drop(columns=drop_cols)
    return frame


def prepare_runtime_compat() -> dict[str, Any]:
    cfg = runtime_paths()
    summary = {
        "figure_output_dir": None,
        "junctions": [],
        "file_aliases": [],
    }
    figure_output_dir = Path(cfg.get("figure_output_dir", str(HISTORICAL_FIGURES_DIR)))
    try:
        ensure_dir(figure_output_dir)
        summary["figure_output_dir"] = str(figure_output_dir)
    except Exception as exc:
        fallback_dir = CODE_DIR / "outputs" / "predictive_loop" / "runtime_figures"
        ensure_dir(fallback_dir)
        summary["figure_output_dir"] = str(fallback_dir)
        summary["figure_output_dir_error"] = str(exc)

    for alias in cfg.get("file_aliases", []):
        alias_path = Path(alias["alias_path"])
        source_path = Path(alias["source_path"])
        result = _ensure_file_alias(alias_path, source_path)
        summary["file_aliases"].append(result)

    for item in cfg.get("junctions", []):
        link_path = Path(item["link_path"])
        target_path = Path(item["target_path"])
        result = _ensure_directory_junction(link_path, target_path)
        summary["junctions"].append(result)

    return summary


def _ensure_file_alias(alias_path: Path, source_path: Path) -> dict[str, Any]:
    result = {
        "alias_path": str(alias_path),
        "source_path": str(source_path),
        "status": "unknown",
    }
    if alias_path.exists():
        result["status"] = "exists"
        return result
    if not source_path.exists():
        result["status"] = "missing_source"
        return result
    alias_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(str(source_path), str(alias_path))
        result["status"] = "hardlink_created"
        return result
    except Exception as exc:
        result["hardlink_error"] = str(exc)
    try:
        shutil.copy2(source_path, alias_path)
        result["status"] = "copied"
        return result
    except Exception as exc:
        result["copy_error"] = str(exc)
        result["status"] = "failed"
        return result


def _ensure_directory_junction(link_path: Path, target_path: Path) -> dict[str, Any]:
    result = {
        "link_path": str(link_path),
        "target_path": str(target_path),
        "status": "unknown",
    }
    if not target_path.exists():
        result["status"] = "missing_target"
        return result
    if link_path.exists():
        try:
            if link_path.resolve() == target_path.resolve():
                result["status"] = "exists"
                return result
        except Exception as exc:
            result["resolve_error"] = str(exc)
        result["status"] = "conflict_exists"
        return result
    try:
        link_path.parent.mkdir(parents=True, exist_ok=True)
    except Exception as exc:
        result["mkdir_error"] = str(exc)
        result["status"] = "skipped_parent_unavailable"
        return result
    cmd_result = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link_path), str(target_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if cmd_result.returncode == 0 and link_path.exists():
        result["status"] = "junction_created"
        return result
    result["cmd_stdout"] = cmd_result.stdout.strip()
    result["cmd_stderr"] = cmd_result.stderr.strip()
    ps_command = (
        f"New-Item -ItemType Junction -Path '{str(link_path)}' -Target '{str(target_path)}' -Force | Out-Null"
    )
    ps_result = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_command],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if ps_result.returncode == 0 and link_path.exists():
        result["status"] = "junction_created"
        return result
    result["ps_stdout"] = ps_result.stdout.strip()
    result["ps_stderr"] = ps_result.stderr.strip()
    result["status"] = "failed"
    return result


def rewrite_runtime_paths_in_source(source: str) -> str:
    cfg = runtime_paths()
    case1_raw = str(cfg.get("case1_source", "")).strip()
    case2_raw = str(cfg.get("case2_source", "")).strip()
    figure_raw = str(
        cfg.get("figure_output_dir", str(CODE_DIR / "outputs" / "predictive_loop" / "runtime_figures"))
    ).strip()

    case1_source = Path(case1_raw) if case1_raw else None
    case2_source = Path(case2_raw) if case2_raw else None
    figure_output_dir = Path(figure_raw) if figure_raw else None
    case2_parent = str(case2_source.parent) if case2_source else ""

    def _quoted(value: str) -> str:
        return json.dumps(value, ensure_ascii=False)

    assignment_rewrites = [
        (r"(?m)^DESKTOP\s*=.*$", f"DESKTOP = {_quoted(case2_parent)}" if case2_parent else None),
        (r"(?m)^FOLDER_ROOT\s*=.*$", "FOLDER_ROOT = DESKTOP"),
        (r"(?m)^CASE1_BASE\s*=.*$", f"CASE1_BASE = {_quoted(str(case1_source))}" if case1_source else None),
        (r"(?m)^_2days_ngfaid\s*=.*$", f"_2days_ngfaid = {_quoted(str(case2_source))}" if case2_source else None),
        (r"(?m)^_2days_plain\s*=.*$", f"_2days_plain = {_quoted(str(case2_source))}" if case2_source else None),
        (r"(?m)^FIGURES_DIR\s*=.*$", f"FIGURES_DIR = {_quoted(str(figure_output_dir))}" if figure_output_dir else None),
    ]
    for pattern, replacement in assignment_rewrites:
        if replacement:
            source = re.sub(pattern, lambda _match, value=replacement: value, source)

    if case2_source:
        save_dir_re = re.compile(r'(?m)^(\s*"save_dir"\s*:\s*).*(,\s*)$')
        source = save_dir_re.sub(
            lambda match: f'{match.group(1)}{_quoted(str(case2_source))}{match.group(2)}',
            source,
        )

    literal_replacements = {
        r"<FIGURE_SOURCE_DIR>": str(
            figure_output_dir
        )
        if figure_output_dir
        else "",
        r"<NGAFID_DATA_DIR>": str(case1_source)
        if case1_source
        else "",
        r"<NGAFID_DATA_DIR>": str(case2_source)
        if case2_source
        else "",
        r"<NGAFID_DATA_DIR>": str(case2_source)
        if case2_source
        else "",
        r"<NGAFID_DATA_DIR>": str(case2_source) if case2_source else "",
        r"<NGAFID_DATA_DIR>": str(case2_source) if case2_source else "",
    }
    for old, new in sorted(literal_replacements.items(), key=lambda item: len(item[0]), reverse=True):
        if new:
            source = source.replace(old, new)
    return source
