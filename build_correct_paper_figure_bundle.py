from __future__ import annotations

import io
import json
import math
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter
from PIL import Image, ImageDraw, ImageFont, ImageOps


CODE_DIR = Path(__file__).resolve().parent
REFERENCE_DIR = Path(
    r"<FIGURE_SOURCE_DIR>"
)
NOTEBOOK_PATH = CODE_DIR / "Optimized_maintenance_2002_fullrun_latest.ipynb"
OUTPUT_ROOT = CODE_DIR / "outputs" / "predictive_loop"

REFERENCE_FIGURES = [
    "baseline_case1_main.png",
    "baseline_case2_main.png",
    "cross_case_comparison.png",
    "reward_ledger_decomp.png",
    "valid_set_consistency.png",
    "liquid_agent_timeline_case1.png",
    "liquid_agent_timeline_case2.png",
    "fig_D_governance_comparison_matrix_case1.png",
    "fig_D_governance_comparison_matrix_case2.png",
    "fig_b1_multi_factory_gantt_case1.png",
    "fig_b1_multi_factory_gantt_case2.png",
    "fig_c2_pareto_frontier_case1.png",
    "fig_c2_pareto_frontier_case2.png",
]

REFERENCE_PDFS = [
    "Main.pdf",
    "Governance.pdf",
    "Agent action.pdf",
]

CASE_FILE_STEMS = {
    "Case 1": "case1",
    "Case 2": "case2",
}

NUMERIC_COLUMNS = [
    "net_reward",
    "net_reward_std",
    "fail_cost",
    "fail_cost_std",
    "pm_cost",
    "pm_cost_std",
    "maintenance_count",
    "maintenance_count_std",
    "n_seeds",
]


@dataclass
class ManifestEntry:
    file: str
    category: str
    source_type: str
    source_path: str
    notes: str


def _format_value(value: float) -> str:
    magnitude = abs(value)
    if magnitude >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if magnitude >= 1_000:
        return f"{value / 1_000:.1f}k"
    if float(value).is_integer():
        return f"{int(value)}"
    return f"{value:.1f}"


def _load_benchmark_output_text() -> str:
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    for cell in notebook.get("cells", []):
        for output in cell.get("outputs", []):
            chunks: list[str] = []
            if "text" in output:
                chunks.append("".join(output["text"]))
            if "data" in output and "text/plain" in output["data"]:
                chunks.append("".join(output["data"]["text/plain"]))
            text = "".join(chunks)
            if "Case 1 real benchmark comparison" in text and "Case 2 real benchmark comparison" in text:
                return text
    raise RuntimeError("Could not find the benchmark output table in the notebook outputs.")


def _parse_case_table(section_text: str) -> pd.DataFrame:
    lines = [line.rstrip("\n") for line in section_text.splitlines() if line.strip()]
    df = pd.read_fwf(io.StringIO("\n".join(lines)))
    if "Unnamed: 0" in df.columns:
        prefix = df["Unnamed: 0"].fillna("").astype(str).replace("nan", "", regex=False).str.strip()
        model = df["model"].fillna("").astype(str).replace("nan", "", regex=False).str.strip()
        df["model"] = (prefix + " " + model).str.strip()
        df = df.drop(columns=["Unnamed: 0"])
    for column in NUMERIC_COLUMNS:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def load_benchmark_tables() -> dict[str, pd.DataFrame]:
    text = _load_benchmark_output_text()
    _, case_block = text.split("=== Case 1 real benchmark comparison ===", maxsplit=1)
    case1_part, case2_part = case_block.split("=== Case 2 real benchmark comparison ===", maxsplit=1)
    case1 = _parse_case_table(case1_part)
    case2 = _parse_case_table(case2_part)
    case1["case"] = "Case 1"
    case2["case"] = "Case 2"
    return {"Case 1": case1, "Case 2": case2}


def _metric_formatter(_: float, __: int | None = None) -> str:
    return ""


def render_benchmark_figure(df: pd.DataFrame, case_label: str, output_base: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Cambria", "DejaVu Serif"],
            "font.size": 12,
            "axes.titlesize": 14,
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )

    panels = [
        ("net_reward", "net_reward_std", "Net reward"),
        ("fail_cost", "fail_cost_std", "Failure cost"),
        ("pm_cost", "pm_cost_std", "PM cost"),
        ("maintenance_count", "maintenance_count_std", "Maintenance count"),
    ]
    colors = ["#0f766e"] + ["#cdd9e5"] * (len(df) - 1)
    edge = "#3b556b"
    x = list(range(len(df)))
    labels = df["model"].astype(str).tolist()

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes = axes.flatten()

    for ax, (metric, err_metric, title) in zip(axes, panels):
        values = df[metric].astype(float).tolist()
        errors = df[err_metric].fillna(0.0).astype(float).tolist() if err_metric in df.columns else None
        bars = ax.bar(
            x,
            values,
            yerr=errors,
            capsize=4,
            color=colors,
            edgecolor=edge,
            linewidth=1.0,
            zorder=3,
        )
        ax.set_title(title, pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=24, ha="right")
        ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.35, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_axisbelow(True)

        max_height = max((bar.get_height() + (errors[i] if errors else 0.0)) for i, bar in enumerate(bars))
        offset = max(max_height * 0.04, 0.15 if "count" in metric else 1.0)
        if metric != "maintenance_count":
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _pos: _format_value(y)))

        for i, (bar, value) in enumerate(zip(bars, values)):
            label_y = bar.get_height() + (errors[i] if errors else 0.0) + offset
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                label_y,
                _format_value(value),
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#1f2937",
            )

    fig.suptitle(f"{case_label}: benchmark comparison", fontsize=18, fontweight="bold", y=0.98)
    fig.text(0.5, 0.94, "Mean +/- s.d. across 3 evaluation seeds", ha="center", fontsize=11, color="#475569")
    fig.tight_layout(rect=[0.02, 0.04, 0.98, 0.92])
    fig.savefig(output_base.with_suffix(".png"), dpi=240, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in [
        Path(r"<LOCAL_PATH>/arial.ttf"),
        Path(r"<LOCAL_PATH>/calibri.ttf"),
        Path(r"<LOCAL_PATH>/times.ttf"),
    ]:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default()


def _fit_image(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    fitted = ImageOps.contain(image, size, method=Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, "white")
    x = (size[0] - fitted.width) // 2
    y = (size[1] - fitted.height) // 2
    canvas.paste(fitted, (x, y))
    return canvas


def create_side_by_side(left_path: Path, right_path: Path, output_path: Path, left_label: str, right_label: str) -> None:
    font_title = _load_font(28)
    font_label = _load_font(22)
    margin = 40
    header_h = 90
    label_h = 44
    cell_size = (1080, 760)

    left = _fit_image(Image.open(left_path).convert("RGB"), cell_size)
    right = _fit_image(Image.open(right_path).convert("RGB"), cell_size)

    canvas = Image.new("RGB", (cell_size[0] * 2 + margin * 3, header_h + label_h + cell_size[1] + margin * 2), "white")
    draw = ImageDraw.Draw(canvas)
    title = "Reference vs recreated benchmark figure"
    draw.text((margin, 24), title, fill="#0f172a", font=font_title)

    left_x = margin
    right_x = margin * 2 + cell_size[0]
    top_y = header_h + label_h
    canvas.paste(left, (left_x, top_y))
    canvas.paste(right, (right_x, top_y))
    draw.text((left_x, header_h), left_label, fill="#334155", font=font_label)
    draw.text((right_x, header_h), right_label, fill="#334155", font=font_label)
    canvas.save(output_path)


def create_gallery(image_paths: Iterable[Path], output_path: Path, title: str) -> None:
    image_paths = list(image_paths)
    font_title = _load_font(34)
    font_label = _load_font(18)
    cols = 3
    thumb_size = (560, 360)
    cell_h = thumb_size[1] + 56
    margin = 28
    header_h = 110
    rows = math.ceil(len(image_paths) / cols)
    canvas = Image.new(
        "RGB",
        (cols * thumb_size[0] + (cols + 1) * margin, header_h + rows * cell_h + (rows + 1) * margin),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 24), title, fill="#0f172a", font=font_title)

    for idx, path in enumerate(image_paths):
        row = idx // cols
        col = idx % cols
        x = margin + col * (thumb_size[0] + margin)
        y = header_h + margin + row * cell_h
        thumb = _fit_image(Image.open(path).convert("RGB"), thumb_size)
        canvas.paste(thumb, (x, y))
        draw.text((x, y + thumb_size[1] + 12), path.name, fill="#334155", font=font_label)

    canvas.save(output_path)


def write_markdown_manifest(output_dir: Path, entries: list[ManifestEntry]) -> None:
    lines = [
        "# Paper-Style Correct Figure Bundle",
        "",
        f"- Generated: {datetime.now().isoformat(timespec='seconds')}",
        "- Rule: redraw only when the underlying numeric table is recoverable without guessing.",
        "- Rule: keep authentic historical notebook figures unchanged when the intermediate rollout tensors are not fully recoverable.",
        "",
        "## Recreated from recoverable benchmark tables",
        "",
        f"- `recreated_from_current_tables/baseline_case1_main_recreated.png`: parsed from notebook benchmark output table with mean +/- s.d. over 3 seeds.",
        f"- `recreated_from_current_tables/baseline_case2_main_recreated.png`: parsed from notebook benchmark output table with mean +/- s.d. over 3 seeds.",
        "",
        "## Copied authentic notebook outputs",
        "",
    ]

    for entry in entries:
        if entry.source_type != "historical_reference_copy":
            continue
        lines.append(f"- `{entry.file}`: copied unchanged from `{entry.source_path}`.")

    lines.extend(
        [
            "",
            "## Why some figures were not redrawn",
            "",
            "- Timeline, valid-action, governance-matrix, and ledger-composite plots depend on fine-grained rollout structures and the missing historical helper module `paper_plotting_fixes.py`.",
            "- Copying the authentic exported figure is more faithful than reverse-engineering missing internals and risking fabricated details.",
            "",
            "## Manifest",
            "",
            "| File | Category | Source type | Notes |",
            "| --- | --- | --- | --- |",
        ]
    )

    for entry in entries:
        lines.append(f"| `{entry.file}` | {entry.category} | {entry.source_type} | {entry.notes} |")

    (output_dir / "FIGURE_PROVENANCE.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = OUTPUT_ROOT / timestamp / "paper_style_correct_figures"
    recreated_dir = output_dir / "recreated_from_current_tables"
    historical_dir = output_dir / "historical_reference"
    comparison_dir = output_dir / "comparison_sheets"
    recreated_dir.mkdir(parents=True, exist_ok=True)
    historical_dir.mkdir(parents=True, exist_ok=True)
    comparison_dir.mkdir(parents=True, exist_ok=True)

    manifest: list[ManifestEntry] = []

    benchmark_tables = load_benchmark_tables()
    for case_label, df in benchmark_tables.items():
        case_stem = CASE_FILE_STEMS[case_label]
        csv_path = recreated_dir / f"{case_stem}_benchmark_with_errorbars.csv"
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        manifest.append(
            ManifestEntry(
                file=str(csv_path.relative_to(output_dir)),
                category="benchmark table",
                source_type="parsed_notebook_output_table",
                source_path=str(NOTEBOOK_PATH),
                notes="Parsed from the real benchmark comparison text block embedded in the notebook output.",
            )
        )

        figure_base = recreated_dir / f"baseline_{case_stem}_main_recreated"
        render_benchmark_figure(df, case_label, figure_base)
        for suffix in (".png", ".pdf"):
            manifest.append(
                ManifestEntry(
                    file=str(figure_base.with_suffix(suffix).relative_to(output_dir)),
                    category="benchmark comparison",
                    source_type="recreated_from_notebook_output_table",
                    source_path=str(NOTEBOOK_PATH),
                    notes="Rebuilt to match the paper-style benchmark layout using mean and standard deviation over 3 seeds.",
                )
            )

    for filename in REFERENCE_FIGURES + REFERENCE_PDFS:
        source = REFERENCE_DIR / filename
        target = historical_dir / filename
        shutil.copy2(source, target)
        manifest.append(
            ManifestEntry(
                file=str(target.relative_to(output_dir)),
                category="historical figure" if source.suffix.lower() != ".pdf" else "historical pdf",
                source_type="historical_reference_copy",
                source_path=str(source),
                notes="Copied unchanged from the authenticated notebook/Overleaf figure directory.",
            )
        )

    create_side_by_side(
        historical_dir / "baseline_case1_main.png",
        recreated_dir / "baseline_case1_main_recreated.png",
        comparison_dir / "baseline_case1_reference_vs_recreated.png",
        "Reference figure",
        "Recreated from benchmark table",
    )
    manifest.append(
        ManifestEntry(
            file=str((comparison_dir / "baseline_case1_reference_vs_recreated.png").relative_to(output_dir)),
            category="comparison sheet",
            source_type="derived_preview",
            source_path=str(historical_dir / "baseline_case1_main.png"),
            notes="Visual sanity check between the historical reference image and the recreated Case 1 benchmark chart.",
        )
    )

    create_side_by_side(
        historical_dir / "baseline_case2_main.png",
        recreated_dir / "baseline_case2_main_recreated.png",
        comparison_dir / "baseline_case2_reference_vs_recreated.png",
        "Reference figure",
        "Recreated from benchmark table",
    )
    manifest.append(
        ManifestEntry(
            file=str((comparison_dir / "baseline_case2_reference_vs_recreated.png").relative_to(output_dir)),
            category="comparison sheet",
            source_type="derived_preview",
            source_path=str(historical_dir / "baseline_case2_main.png"),
            notes="Visual sanity check between the historical reference image and the recreated Case 2 benchmark chart.",
        )
    )

    gallery_images = [
        recreated_dir / "baseline_case1_main_recreated.png",
        recreated_dir / "baseline_case2_main_recreated.png",
        historical_dir / "cross_case_comparison.png",
        historical_dir / "reward_ledger_decomp.png",
        historical_dir / "valid_set_consistency.png",
        historical_dir / "liquid_agent_timeline_case1.png",
        historical_dir / "liquid_agent_timeline_case2.png",
        historical_dir / "fig_D_governance_comparison_matrix_case1.png",
        historical_dir / "fig_D_governance_comparison_matrix_case2.png",
        historical_dir / "fig_b1_multi_factory_gantt_case1.png",
        historical_dir / "fig_b1_multi_factory_gantt_case2.png",
        historical_dir / "fig_c2_pareto_frontier_case1.png",
        historical_dir / "fig_c2_pareto_frontier_case2.png",
    ]
    create_gallery(gallery_images, output_dir / "paper_style_gallery.png", "Paper-style figure gallery")
    manifest.append(
        ManifestEntry(
            file="paper_style_gallery.png",
            category="gallery",
            source_type="derived_preview",
            source_path=str(output_dir),
            notes="Contact sheet of the recreated benchmark charts plus the selected authentic historical figures.",
        )
    )

    write_markdown_manifest(output_dir, manifest)
    (output_dir / "bundle_manifest.json").write_text(
        json.dumps([asdict(entry) for entry in manifest], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(output_dir)


if __name__ == "__main__":
    main()
