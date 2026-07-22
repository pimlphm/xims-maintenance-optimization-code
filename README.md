# X-IMS governed maintenance-optimization code

## Purpose

Sanitized source, tests, configuration templates, and reproducibility support for governed and interpretable maintenance optimization.

## First validation command

```powershell
python -m compileall .
```

Install optional dependencies with `python -m pip install -r requirements.txt` in an isolated environment.

## Data and path configuration

TEP, NGAFID, checkpoints, and large predictive-loop outputs are not included; configure placeholders before full runs.

Local absolute paths in the working copies were replaced with placeholders such as `<TEP_CASE_DIR>`, `<NGAFID_DATA_DIR>`, `<DATA_ROOT>`, and `<FIGURE_SOURCE_DIR>`. Search for angle-bracket placeholders and configure them for the target machine before execution.

## Release status

- Notebook outputs and execution counters were removed.
- Caches, generated outputs, raw data, weights, backups, manuscripts, and publication PDFs were excluded.
- No credential value is intentionally included; optional Kimi access reads environment variables only.
- Public reuse remains subject to dataset terms, contributor approval, and selection of a software license.

## Repository status

This repository is a public, sanitized research-software pre-release. No explicit software licence has yet been approved. Public visibility does not by itself grant general permission to copy, modify or redistribute the software; those reuse terms will be defined after the rights holders and contributors select a licence and confirm compatibility with the reused datasets, upstream project modules and libraries.

Current tagged pre-release: `v0.2.0` (2026-07-23).

The DMP OPIDoR field-by-field software questionnaire is available at `docs/DMP_OPIDoR_questionnaire.md`.

## Web GUI

Open the public, browser-based maintenance-decision sandbox:

**https://pimlphm.github.io/xims-maintenance-optimization-code/**

The GUI exposes a transparent illustrative decision model. Users can vary health, degradation, anomaly evidence, and cost assumptions; compare defer, inspection, preventive-maintenance, and replacement actions; and inspect the calculation behind the recommendation. It is a lightweight companion to the full optimization workflows and is not a certified operational or safety-critical decision system.

## Plug-in interface

GMO-CODE can also be embedded as a dependency-free Python plug-in. The plug-in exposes the same bounded, transparent decision contract as the browser sandbox:

```python
from gmo_plugin import create_plugin

plugin = create_plugin()
result = plugin.evaluate({
    "health": 0.58,
    "degradation": 0.48,
    "anomaly": 0.35,
    "failureCost": 100,
    "downtimeCost": 30,
    "inspectionCost": 8,
    "preventiveCost": 25,
    "replacementCost": 55,
})
print(result["recommendation"])
```

Hosts can discover the entry point from `plugin_manifest.json` or call `register_plugin(registry)`. The plug-in returns JSON-compatible data and never starts a server, opens a window, or controls equipment.

## Architecture and interfaces

- [Software architecture](docs/SOFTWARE_ARCHITECTURE.md)
- [Plug-in contract](docs/PLUGIN_INTERFACE.md)
- [Interactive GUI](https://pimlphm.github.io/xims-maintenance-optimization-code/)
- Python entry point: `gmo_plugin:create_plugin`
- Machine-readable manifest: `plugin_manifest.json`
