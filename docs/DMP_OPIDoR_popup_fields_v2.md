# GMO-CODE — DMP OPIDoR popup fields v2

Updated: 2026-07-23

Public repository: https://github.com/pimlphm/xims-maintenance-optimization-code  
Versioned public release: https://github.com/pimlphm/xims-maintenance-optimization-code/releases/tag/v0.2.0

This supplement gives one value for every field shown in the DMP OPIDoR popups. Add each record separately.

## Software typology

- **Primary typologies:** `Standalone software`; `Plug-in`; `Software component`
- **Additional typologies:** `Application software`; `Web application`; `Optimization software`; `Decision-support software`; `Machine-learning software`; `Computational notebook`

## 1. Documentation — Linked references

### Record 1 — README and user guide

- **Resource title:** `GMO-CODE README and user guide`
- **Resource identifier:** `https://github.com/pimlphm/xims-maintenance-optimization-code/blob/main/README.md`
- **Resource identifier type:** `URL`
- **Audience:** `Users and developers`

### Record 1A — Interactive web GUI

- **Resource title:** `GMO-CODE interactive governed-maintenance decision interface`
- **Resource identifier:** `https://pimlphm.github.io/xims-maintenance-optimization-code/`
- **Resource identifier type:** `URL`
- **Audience:** `Researchers, users and developers`

### Record 1B — Software architecture

- **Resource title:** `GMO-CODE dual-delivery software architecture specification`
- **Resource identifier:** `https://github.com/pimlphm/xims-maintenance-optimization-code/blob/main/docs/SOFTWARE_ARCHITECTURE.md`
- **Resource identifier type:** `URL`
- **Audience:** `Developers, maintainers, integrators, reviewers and data stewards`

### Record 1C — Plug-in interface contract

- **Resource title:** `GMO-CODE Python plug-in interface and integration contract`
- **Resource identifier:** `https://github.com/pimlphm/xims-maintenance-optimization-code/blob/main/docs/PLUGIN_INTERFACE.md`
- **Resource identifier type:** `URL`
- **Audience:** `Host-application developers, software integrators and maintainers`

### Record 2 — Code catalogue

- **Resource title:** `GMO-CODE code catalogue`
- **Resource identifier:** `https://github.com/pimlphm/xims-maintenance-optimization-code/blob/main/CODE_CATALOG.md`
- **Resource identifier type:** `URL`
- **Audience:** `Developers and code reviewers`

### Record 3 — Predictive-loop engineering guide

- **Resource title:** `GMO-CODE predictive-loop engineering and reproducibility guide`
- **Resource identifier:** `https://github.com/pimlphm/xims-maintenance-optimization-code/blob/main/PREDICTIVE_LOOP_ENGINEERING_FOR_PDM.md`
- **Resource identifier type:** `URL`
- **Audience:** `Developers, researchers and reviewers`

### Record 4 — Project and dependency map

- **Resource title:** `GMO-CODE predictive-loop project and upstream-module map`
- **Resource identifier:** `https://github.com/pimlphm/xims-maintenance-optimization-code/blob/main/predictive_loop_project_map.md`
- **Resource identifier type:** `URL`
- **Audience:** `Developers and maintainers`

### Record 5 — Dependency declaration

- **Resource title:** `GMO-CODE Python dependency declaration`
- **Resource identifier:** `https://github.com/pimlphm/xims-maintenance-optimization-code/blob/main/requirements.txt`
- **Resource identifier type:** `URL`
- **Audience:** `Users and developers`

### Record 6 — Source and checksum manifest

- **Resource title:** `GMO-CODE source and integrity manifest`
- **Resource identifier:** `https://github.com/pimlphm/xims-maintenance-optimization-code/blob/main/SOURCE_MANIFEST.csv`
- **Resource identifier type:** `URL`
- **Audience:** `Developers, reviewers and repository curators`

### Record 7 — Security and limitations

- **Resource title:** `GMO-CODE security, data-exclusion and limitation notice`
- **Resource identifier:** `https://github.com/pimlphm/xims-maintenance-optimization-code/blob/main/SECURITY_AND_LIMITATIONS.md`
- **Resource identifier type:** `URL`
- **Audience:** `Users, developers and data stewards`

### Record 8 — DMP questionnaire

- **Resource title:** `GMO-CODE DMP OPIDoR software questionnaire`
- **Resource identifier:** `https://github.com/pimlphm/xims-maintenance-optimization-code/blob/main/docs/DMP_OPIDoR_questionnaire.md`
- **Resource identifier type:** `URL`
- **Audience:** `Project members and data stewards`

### Documentation — Additional information

> The public repository provides user, developer, reproducibility, integrity, security and data-management documentation. The README gives the validation entry point and external-data configuration. The code catalogue, predictive-loop engineering guide and project map document the principal modules, workflow and upstream-module boundaries. The requirements file records declared dependencies, while the source manifest supports integrity review. Security, external-service configuration, data exclusions, reuse constraints and known limitations are documented separately. Documentation is written in English and versioned with the public source release.

## 2. Development cost popup

Do not keep `Training` unless training is genuinely the cost being recorded.

- **Cost type:** `Personnel / staff time` — select the closest available value, or type this value.
- **Amount:** `[enter the amount approved in the X-IMS/ANR project budget]`
- **Currency:** `EUR`
- **Title:** `GMO-CODE research-software development, testing and preservation`
- **Description:** `Development involves project-funded research staff time and institutional computing and storage resources. Additional effort is required for optimization-model development, testing, experiment configuration, documentation, repository preparation and long-term preservation. Full deep-reinforcement-learning and sensitivity experiments may require substantial CPU/GPU time. The public package relies mainly on open-source Python libraries and does not include a separately purchased runtime licence. The amount reported here must correspond to the software-related budget line approved by the project.`

The exact amount cannot be inferred from the code. It must come from the approved project budget. Do not invent an amount. If no separate software budget line exists and the form requires a numeric direct cost, record `0 EUR` only if the title is changed to `No separately identified direct software cost` and the description explicitly states that staff time and institutional resources are provided in kind.

## 3. Programming language popup

- **Name of the programming language:** `Python`
- **Version of the programming language:** `Python 3.11 (notebook metadata records 3.11.14; dependencies are not locked)`

YAML, JSON, CSV, Markdown and TeX are configuration, interchange or documentation formats, not additional programming languages for this field.

## 4. Dependencies popups

Add one record per dependency. Versions are deliberately reported as unpinned because `v0.2.0` does not contain a lock file.

| Dependency Name | Dependency version | Dependency URI |
| --- | --- | --- |
| JupyterLab or Jupyter Notebook | Not pinned in v0.2.0 | https://jupyter.org/ |
| joblib | Not pinned in v0.2.0 | https://pypi.org/project/joblib/ |
| Keras | Not pinned in v0.2.0 | https://pypi.org/project/keras/ |
| matplotlib | Not pinned in v0.2.0 | https://pypi.org/project/matplotlib/ |
| NumPy | Not pinned in v0.2.0 | https://pypi.org/project/numpy/ |
| pandas | Not pinned in v0.2.0 | https://pypi.org/project/pandas/ |
| Pillow | Not pinned in v0.2.0 | https://pypi.org/project/pillow/ |
| prettytable | Not pinned in v0.2.0 | https://pypi.org/project/prettytable/ |
| PyYAML | Not pinned in v0.2.0 | https://pypi.org/project/PyYAML/ |
| requests | Not pinned in v0.2.0 | https://pypi.org/project/requests/ |
| scikit-learn | Not pinned in v0.2.0 | https://pypi.org/project/scikit-learn/ |
| SciPy | Not pinned in v0.2.0 | https://pypi.org/project/scipy/ |
| SymPy | Not pinned in v0.2.0 | https://pypi.org/project/sympy/ |
| TensorFlow | Not pinned in v0.2.0 | https://pypi.org/project/tensorflow/ |
| PyTorch | Not pinned in v0.2.0 | https://pypi.org/project/torch/ |
| Project-specific upstream modules: model, utility, preProcessingDataTEP, process_ngfaid_data and marl_enhancements | Not publicly versioned in v0.2.0 | https://github.com/pimlphm/xims-maintenance-optimization-code/blob/main/predictive_loop_project_map.md |

Do not treat the five project-specific module names as ordinary PyPI packages. They are upstream or local workflow components, and some are absent from the sanitized public package.

### Runtime environment — Additional information

> GMO-CODE is distributed as Python modules, a dependency-free Python plug-in façade, one Jupyter notebook with a corresponding Python export, a standalone browser GUI, YAML and JSON configuration, CSV support and audit tables, Markdown documentation and small TeX methodology fragments. The notebook metadata records Python 3.11.14, while research-workflow dependency versions remain unpinned in v0.2.0. The plug-in itself requires only Python 3.10 or later and the standard library. The package was prepared and validated on Microsoft Windows. CPU execution is supported for many analyses; full deep-reinforcement-learning, multi-agent and sensitivity experiments may benefit from a CUDA-capable GPU. TEP and NGAFID data, checkpoints and large generated outputs are not distributed. Several complete-workflow imports refer to project-specific upstream modules documented in the project map and should not be installed from PyPI by name.

## 5. Software preservation — catalogue/repository popup

- **Select or add the catalogue (or repository) in which the software is referenced:** `GitHub`
- **Indicate the persistent identifier:** `https://github.com/pimlphm/xims-maintenance-optimization-code/releases/tag/v0.2.0`
- **Then specify the ID type:** `URL`

### Referencing — Additional information

> Version 0.2.0 is publicly referenced by a version-specific GitHub release URL. No software DOI or Software Heritage persistent identifier has yet been assigned. A later approved release should be deposited in a trusted research repository such as Zenodo or Recherche Data Gouv to obtain a DOI; the DMP record must then be updated without replacing the existing GitHub release reference.

### Software Heritage field

Leave the SWHID field empty until an actual `swh:1:...` identifier has been verified.

## 6. Scientific dissemination popups

### Has information about this software already been published? — Record 1

- **Resource title:** `GMO-CODE public source-code release v0.2.0`
- **Resource identifier:** `https://github.com/pimlphm/xims-maintenance-optimization-code/releases/tag/v0.2.0`
- **Resource identifier type:** `URL`
- **Audience:** `Researchers, users and developers` — fill this only if the popup displays an Audience field.

### Associated publication — Record 1

- **Resource title:** `Cross scenarios interpretable quantification of maintenance action effects on system health via liquid Kolmogorov–Arnold operator based framework`
- **Resource identifier:** `10.1016/j.ress.2026.112898`
- **Resource identifier type:** `DOI`

This is the published upstream maintenance-impact work used by the optimization workflow.

### Associated optimization manuscript

- **Resource title:** `Governable and interpretable deep reinforcement learning for industrial maintenance optimization`
- **Resource identifier:** leave empty until a DOI, HAL identifier, arXiv identifier or public publisher URL is assigned.
- **Resource identifier type:** leave empty until the identifier exists.

Do not invent an identifier. If the OPIDoR popup requires an identifier before saving, do not add the manuscript as a publication yet; add it after a public identifier is assigned.

## 7. Values that must remain unclaimed

- Optimization-manuscript DOI or public identifier: not assigned.
- Software DOI: not assigned.
- Software Heritage SWHID: not assigned.
- Exact dependency versions: not pinned.
- Development cost amount: must be taken from the approved budget.
- Software licence: not yet assigned; public visibility alone does not grant general reuse permission.
