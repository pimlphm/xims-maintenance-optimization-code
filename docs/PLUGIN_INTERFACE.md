# GMO-CODE plug-in interface

## Purpose

GMO-CODE v0.2.0 provides a dependency-free Python plug-in façade for hosts that need a transparent maintenance-decision result without embedding the browser interface. The plug-in is a software component as well as part of the standalone application. It does not start a server, open a window or issue equipment commands.

## Discovery

Hosts can inspect [`plugin_manifest.json`](../plugin_manifest.json). The stable v1 entry point is:

```text
gmo_plugin:create_plugin
```

## Direct use

```python
from gmo_plugin import create_plugin

plugin = create_plugin()
description = plugin.describe()
result = plugin.evaluate({"health": 0.58, "degradation": 0.48, "anomaly": 0.35})
```

Missing cost fields receive the documented degrading-scenario defaults.

## Registration

`register_plugin(registry)` supports either a mutable mapping or a host object exposing `register(plugin_id, factory)`:

```python
from gmo_plugin import register_plugin

factories = {}
register_plugin(factories)
plugin = factories["org.xims.gmo.maintenance-decision"]()
```

## Input contract

`evaluate(payload)` accepts a mapping with the following JSON-compatible fields:

| Field | Type | Rule |
| --- | --- | --- |
| `health` | number | finite; clamped to 0–1 |
| `degradation` | number | finite; clamped to 0–1 |
| `anomaly` | number | finite; clamped to 0–1 |
| `failureCost` | number | finite and non-negative |
| `downtimeCost` | number | finite and non-negative |
| `inspectionCost` | number | finite and non-negative |
| `preventiveCost` | number | finite and non-negative |
| `replacementCost` | number | finite and non-negative |

## Output contract

The return value is JSON-compatible and contains:

- plug-in identity and API version;
- normalized inputs;
- risk score and qualitative band;
- recommended action;
- all ranked alternatives and expected costs;
- complete cost ledger, explanation and advisory boundary.

The formulas match the public browser sandbox in `docs/assets/engine.mjs`. This v1 contract is deterministic and performs no file, network or process I/O.

## Safety and governance

The interface supports research analysis and integration testing. A host remains responsible for authentication, data validation, authorization, logging, human approval and operational safety. The recommendation must not be wired directly to autonomous equipment control.
