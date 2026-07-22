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

Current tagged pre-release: `v0.1.0` (2026-07-22).

The DMP OPIDoR field-by-field software questionnaire is available at `docs/DMP_OPIDoR_questionnaire.md`.

## Web GUI

Open the public, browser-based maintenance-decision sandbox:

**https://pimlphm.github.io/xims-maintenance-optimization-code/**

The GUI exposes a transparent illustrative decision model. Users can vary health, degradation, anomaly evidence, and cost assumptions; compare defer, inspection, preventive-maintenance, and replacement actions; and inspect the calculation behind the recommendation. It is a lightweight companion to the full optimization workflows and is not a certified operational or safety-critical decision system.
