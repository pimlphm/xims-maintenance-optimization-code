# GMO-CODE software architecture

## Architectural intent

GMO-CODE v0.2.0 has two delivery surfaces over the same bounded, transparent decision contract:

1. a standalone browser application for researchers and reviewers;
2. a Python plug-in/software component for integration into a host application.

Neither surface autonomously controls equipment. The broader notebook and research modules remain a separate reproducibility layer.

```mermaid
flowchart LR
    U[Researcher or reviewer] --> GUI[Standalone browser GUI]
    H[Host application] --> P[Python plug-in API v1]
    GUI --> C[Governed decision contract]
    P --> C
    C --> R[Risk proxy]
    C --> L[Transparent action-cost ledger]
    R --> O[Recommendation plus all alternatives]
    L --> O
    O --> U
    O --> H
    N[Research notebooks and optimization modules] -. reproducibility context .-> C
```

## Components

| Component | Responsibility | Interface |
| --- | --- | --- |
| Browser GUI | Interactive scenario input, visualization and explanation | `docs/index.html` and `docs/assets/app.mjs` |
| JavaScript decision engine | Deterministic risk and expected-cost calculation | `evaluateDecision(input)` in `docs/assets/engine.mjs` |
| Python plug-in façade | Host-neutral discovery, evaluation and registration | `gmo_plugin:create_plugin` and `gmo_plugin:register_plugin` |
| Plug-in manifest | Machine-readable identity, API version and entry points | `plugin_manifest.json` |
| Research layer | Optimization, predictive-loop, sensitivity and reproducibility workflows | notebooks, Python modules, YAML/JSON configuration and project map |

## User interface

The public GUI runs entirely in the browser. It exposes condition evidence and cost assumptions, renders all four candidate actions, highlights the least-cost recommendation and retains the full decision ledger. No GUI input is uploaded to a server.

## Plug-in interface

The plug-in accepts a mapping and returns a JSON-compatible dictionary. Discovery metadata is available from `describe()` and the manifest. See [PLUGIN_INTERFACE.md](PLUGIN_INTERFACE.md) for the versioned input/output contract and registration examples.

## Research-layer boundary

The plug-in deliberately does not pretend to expose every notebook, data pipeline or deep-reinforcement-learning workflow. Those assets can have external data, model and project-module requirements. The v1 plug-in is a small integration façade for the transparent illustrative decision model that can be tested without those dependencies.

## Governance and trust boundary

- inputs and costs remain explicit;
- all alternatives remain visible in the output;
- the result includes an advisory boundary;
- host software owns authentication, authorization, provenance and human approval;
- operational control requires a separate safety case and is outside this software's scope.
