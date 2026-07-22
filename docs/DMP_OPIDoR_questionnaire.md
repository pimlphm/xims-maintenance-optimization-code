# GMO-CODE — DMP OPIDoR “Software, source code” questionnaire

This document follows the exact five-part **Codes and Softwares** questionnaire shown in DMP OPIDoR.

It describes the uploadable code from `Optimized maintenance for RESS`. It does **not** modify the existing **TEP / HI CONSTRUCTION CODE** entry or the separate **MII-CODE** entry.

## 使用说明

- **[选择]**：从下拉框选择最接近的值。
- **[逐项添加]**：点击 **Add an element**，每项单独添加。
- **[直接粘贴]**：英文段落可直接放入富文本框。
- **[暂留空]**：当前没有经核实的公开 URL、DOI 或 SWHID。
- **[需确认]**：项目负责人保存前确认日期、作者、角色和许可。

## Research-output identity

- **Recommended short name:** `GMO-CODE`
- **Recommended name:** `Code for governable and interpretable industrial maintenance optimization`
- **Questionnaire:** `Software, source code`
- **Guidance:** `Recherche Data Gouv - Collège Codes sources et logiciels`
- **Current package:** `XIMS_Maintenance_Optimization_Code_20260722.zip`

# 1. General description of the software

## 1.1 Definition and name of the software

### Full name of the software

**[直接填写]**

> Code for governable and interpretable industrial maintenance optimization

### Description of the software

**[直接粘贴]**

> GMO-CODE is research software for governable, interpretable and auditable industrial maintenance optimization. It combines upstream health indicators, remaining-useful-life estimates and maintenance-impact information with feasible-action masks, safety and logistics constraints, explicit techno-economic cost and reward ledgers, reinforcement-learning and multi-agent policy comparisons, and Nash-stability and governance audits. The package supports two principal cases: maintenance decision support for the Tennessee Eastman Process and coordinated fleet or aviation maintenance using NGAFID-derived inputs. It contains 35 principal Python modules, five regression and contract-test modules, one sanitized Jupyter notebook with a matching Python export, configuration templates, small verified result tables and reproducibility documentation. Raw datasets, trained model weights, large generated run directories, notebook outputs, publication files and credentials are excluded. The software is intended for predictive-maintenance research and is not certified for autonomous control of safety-critical industrial assets.

### Research output type

**[选择]**

> Software

### URL of the site describing the software (or project)

**[直接填写；公开仓库]**

> https://github.com/pimlphm/xims-maintenance-optimization-code

该 URL 指向公开 GitHub 仓库。

### Development start date

**[需确认；界面格式为 mm/dd/yyyy]**

> 05/04/2026

这是当前保存的主维护优化 notebook 最早可核实的本地创建日期。若项目日志证明开发开始得更早，应使用正式项目记录替换。

### First version release date

**[直接填写；mm/dd/yyyy]**

> 07/22/2026

这是公开 GitHub `v0.1.0` 预发布版本的首次发布日期。

### Principal areas of application

**[按优先顺序选择界面中存在的最接近值]**

1. Engineering and technology
2. Computer and information sciences
3. Artificial intelligence
4. Operations research
5. Industrial and manufacturing engineering

### Others applications

**[逐项添加]**

- Predictive maintenance optimization
- Governable maintenance decision support
- Industrial process maintenance
- Fleet and aviation maintenance coordination
- Techno-economic maintenance assessment
- Multi-agent maintenance planning

### Keywords (include vocabulary, thesaurus or lexicon)

**[逐项添加]**

- Predictive maintenance
- Maintenance optimization
- Governable artificial intelligence
- Explainable reinforcement learning
- Multi-agent reinforcement learning
- Feasibility shielding
- Reward ledger
- Nash stability
- Tennessee Eastman Process
- NGAFID
- Maintenance decision support
- Reliability engineering

### Software version number

**[建议填写]**

> 0.2.0

当前公开版本为预发布版本 `0.2.0`。该版本新增可集成的 Python plug-in、机器可读 manifest、软件架构说明和公开 GUI。软件许可、项目特定依赖和完整外部数据复现尚未最终确认；条件满足后可发布 `1.0.0`。

### What is (or are) the software typology(ies)?

**[选择或逐项输入]**

- Standalone software
- Plug-in
- Software component
- Application software
- Web application
- Optimization software
- Decision-support software
- Machine-learning software
- Computational notebook

### Is your software linked to any other research products?

**[点击 Add an element；以下每一组建立一个独立关联产品]**

#### Linked product 1 — existing TEP research output

- **Full name:** `Simulation data Tennessee Eastman Process`
- **Briefly describe the research output:** `Simulation data and derived health or prognostic inputs from the Tennessee Eastman Process used by the industrial maintenance-optimization case. This product is already represented by the existing TEP entry and must not be duplicated or modified.`
- **Research product persistent identifier:** `Not yet assigned`
- **Research product identifier type:** leave blank until an identifier is assigned.
- **Version number:** `Not specified`
- **License:** `Not yet specified in the existing TEP record`

#### Linked product 2 — MII-CODE

- **Full name:** `Code for interpretable maintenance-impact identification using C-MAPSS and NGAFID`
- **Briefly describe the research output:** `Public research software that produces interpretable maintenance-impact and health information used as an upstream input to the maintenance-optimization workflow.`
- **Research product persistent identifier:** `https://github.com/pimlphm/xims-maintenance-impact-code`
- **Research product identifier type:** `URL`
- **Version number:** `0.2.0`
- **License:** `Not yet assigned; publicly visible source with no general reuse licence`

#### Linked product 3 — NGAFID

- **Full name:** `A Large-Scale Annotated Multivariate Time Series Aviation Maintenance Dataset from the NGAFID`
- **Briefly describe the research output:** `Public aviation flight and maintenance-label dataset used to construct and evaluate the fleet maintenance-optimization case.`
- **Research product persistent identifier:** `10.5281/zenodo.6624956`
- **Research product identifier type:** `DOI`
- **Version number:** `v1`
- **License:** `Creative Commons Attribution 4.0 International (CC BY 4.0)`

#### Linked product 4 — upstream journal article

- **Full name:** `Cross scenarios interpretable quantification of maintenance action effects on system health via liquid Kolmogorov-Arnold operator based framework`
- **Briefly describe the research output:** `Peer-reviewed article describing the upstream interpretable maintenance-impact framework used by the optimization workflow.`
- **Research product persistent identifier:** `10.1016/j.ress.2026.112898`
- **Research product identifier type:** `DOI`
- **Version number:** `Version of Record, 2026`
- **License:** `No Creative Commons licence is specified in the accessible publisher record; Elsevier publisher terms apply.`

#### Linked product 5 — associated optimization manuscript

- **Full name:** `Governable and interpretable deep reinforcement learning for industrial maintenance optimization`
- **Briefly describe the research output:** `Associated manuscript describing governable reinforcement-learning maintenance optimization, feasibility shielding, ledger-aligned rewards and the TEP and fleet case studies.`
- **Research product persistent identifier:** `Not yet assigned`
- **Research product identifier type:** leave blank until a DOI or repository identifier is assigned.
- **Version number:** `Manuscript version, 2026`
- **License:** `Not yet specified`

### Does the development of this software involve costs?

**[建议选择]**

> Yes

如允许说明，填写：

> Development involves project-funded staff time, computing and storage, preparation of simulation and fleet inputs, reinforcement-learning experiments, test and audit development, documentation, repository preparation and long-term preservation. Some full training and multi-agent experiments can require substantial CPU, GPU and storage resources. The packaged software uses open-source Python libraries and does not currently require a paid runtime licence. No separate software-specific cost line has been identified in this DMP record.

### Contact person

**[建议沿用项目当前联系人；需确认]**

> Nguyen Thi Phuong Khanh — Contact Person

# 2. Tools and execution environment

## 2.1 Development environment

### Do you use a software forge?

**[当前选择或输入]**

> GitHub

### If so, provide the link to the code repository or the access URL

**[直接填写]**

> https://github.com/pimlphm/xims-maintenance-optimization-code

### How to access the source code?

**[当前选择最接近的值]**

> Open access through the public GitHub repository. The source is publicly viewable, but reuse terms remain undefined until an explicit software licence is approved.

若界面只有简化选项，选择 **Open access**。

### Do you use a Version Control System (VCS)?

**[当前建议]**

> Git

当前主分支为 `main`，GitHub 私有仓库保存版本历史；版本化 ZIP、来源清单和 SHA-256 校验值继续用于归档完整性验证。

### What tests were used to verify the code quality?

**[选择界面中存在的最接近值]**

- Unit or regression tests
- Contract tests
- Functional or smoke tests
- Syntax or compilation tests
- Configuration parsing tests
- Reproducibility or archive-integrity tests
- Security or sensitive-information scanning
- Manual review

### Do you use a continuous integration framework?

**[选择]**

> No

### What, if any, is the URL of the continuous integration framework?

**[暂留空]**

### Additional information

**[直接粘贴]**

> The upload package contains five regression and contract-test modules. In the portable validation subset, 19 tests passed, one was skipped and three integration checks were intentionally deselected because they require notebook output streams, timestamped backup directories or generated run directories that are deliberately excluded from the public package. All packaged Python files passed syntax compilation. The sanitized notebook passed JSON parsing, the predictive-loop YAML configuration passed safe parsing, and the ZIP passed integrity and fresh-extraction checks. Automated scans found no residual personal absolute path, email address or high-confidence credential value. Notebook outputs and execution counters were removed, and raw datasets, checkpoints, caches, duplicate backups, manuscripts and publication PDFs were excluded.

## 2.2 Documentation

### Provide links to user and/or developer documentation, if possible

**[逐项添加；公开链接]**

- `https://github.com/pimlphm/xims-maintenance-optimization-code/blob/main/README.md`
- `https://github.com/pimlphm/xims-maintenance-optimization-code/blob/main/CODE_CATALOG.md`
- `https://github.com/pimlphm/xims-maintenance-optimization-code/blob/main/SOURCE_MANIFEST.csv`
- `https://github.com/pimlphm/xims-maintenance-optimization-code/blob/main/requirements.txt`
- `https://github.com/pimlphm/xims-maintenance-optimization-code/tree/main/configs`
- `https://github.com/pimlphm/xims-maintenance-optimization-code/blob/main/PREDICTIVE_LOOP_ENGINEERING_FOR_PDM.md`
- `https://github.com/pimlphm/xims-maintenance-optimization-code/blob/main/predictive_loop_project_map.md`
- `https://github.com/pimlphm/xims-maintenance-optimization-code/blob/main/SECURITY_AND_LIMITATIONS.md`
- `https://github.com/pimlphm/xims-maintenance-optimization-code/blob/main/docs/DMP_OPIDoR_questionnaire.md`

### Additional information

**[直接粘贴]**

> Documentation distributed with the package includes a README, a catalogue describing every principal Python module and notebook, a source manifest with provenance and SHA-256 checksums, a dependency list, environment and configuration templates, predictive-loop engineering and project maps, Nash and governance methodology reports, audit vignettes, result summaries, security and limitation notes, and a licence-review notice. The package includes small source tables and audit records required to understand the reported workflows. Stable documentation URLs will be added after repository deposit.

## 2.3 Runtime environment

### What programming languages are used in the software?

**[逐项添加]**

- Python

YAML、JSON、CSV、Markdown 和 TeX 是配置、数据交换或文档格式，不应作为主要编程语言填写。

### What operating system(s) allows the code to run?

**[已验证的选择]**

- Microsoft Windows

代码总体采用跨平台 Python，但当前净化包尚未在 Linux/macOS 上完成带外部数据的完整验证。在验证前只登记 Windows 为已验证平台。

### What dependencies are required to use the software?

**[逐项添加主要外部依赖]**

- Python 3
- Jupyter Notebook or JupyterLab
- joblib
- Keras
- matplotlib
- NumPy
- pandas
- Pillow
- prettytable
- PyYAML
- requests
- scikit-learn
- SciPy
- SymPy
- TensorFlow
- PyTorch
- pytest, for executing the packaged tests

当前 `requirements.txt` 还保留若干项目特定模块名：`marl_enhancements`、`model`、`preProcessingDataTEP`、`process_ngfaid_data` 和 `utility`。这些不是应当默认从 PyPI 安装的普通第三方依赖；完整上游工作流可能需要对应项目模块或 notebook 内替代实现。正式 `1.0.0` 发布前应整理依赖文件并锁定经过验证的版本。

### Additional information

**[直接粘贴]**

> The software is distributed as Python modules, one Jupyter notebook with a matching Python export, YAML and JSON configuration, CSV support and audit tables, Markdown documentation and small TeX methodology fragments. It was prepared and validated on Microsoft Windows. CPU execution is supported for many analyses, while full deep reinforcement-learning, multi-agent and sensitivity experiments may benefit from a CUDA-capable GPU. TEP, NGAFID, model checkpoints and large predictive-loop outputs are not included and must be configured separately. Optional Kimi access uses environment variables represented by empty fields in `.env.example`; no credential value is distributed. Exact Python and library versions are not yet pinned. Several names in the current requirements file refer to project-specific modules rather than public third-party packages and must be resolved before a formal public release.

# 3. Software preservation

## 3.1 Referencing

### Indicate the catalogue(s) where the software is referenced, and its persistent identifier

**[当前暂留空]**

目前没有经核实的公开软件目录记录或持久标识符。公开发布后应添加存储库名称、软件 DOI 和公开仓库 URL。

### Additional information

**[直接粘贴]**

> No public catalogue record or persistent software identifier has yet been assigned. The preservation package currently consists of the versioned ZIP, 35 principal Python modules, five test modules, one sanitized notebook and its Python export, configuration templates, small audit and reproducibility tables, documentation, a source manifest and SHA-256 integrity information. After contributor and licence approval, a tagged release should be deposited in a trusted research repository that assigns a DOI. Raw third-party datasets, checkpoints and large generated experiment trees are not part of the preserved public software package.

## 3.2 Long-term archiving

### If the software is archived in the Software Heritage archive, indicate its SWHID identifier

**[暂留空]**

公开代码仓库被 Software Heritage 收录后，再填写实际 `swh:1:...` 标识符。

# 4. Legal issues

## 4.1 What are the legal aspects related to this software?

### List the authors of the software

**[需确认后添加]**

- Weikun DENG — Software author / Lead developer

软件作者身份必须反映实际代码著作权贡献，不能仅依据论文署名自动扩展。

### List the main contributors to the software and assign each one a role

**[需项目组确认后逐项添加]**

- Weikun DENG — Conceptualization; Methodology; Software; Investigation; Validation; Testing; Documentation
- Nguyen Thi Phuong Khanh — Supervision; Methodology; Validation; Contact person
- Phuc DO — Supervision; Methodology; Validation
- Kamal MEDJAHER — Supervision; Project administration; Validation

这些是依据本地论文作者与项目材料整理的建议角色，保存前必须确认。

### Under what licence(s) is, or will, the software be distributed?

**[当前不要选择尚未批准的许可]**

> Licence not yet assigned; rights-holder review required before public distribution.

项目组可在权属和兼容性审查后考虑 **MIT License**，但在批准前不能把 MIT 填成当前许可。批准后应将 ZIP 中的许可审查说明替换为正式 `LICENSE` 文件。

### Additional information

**[直接粘贴]**

> No explicit software licence was found in the retained source folders. The source is publicly visible on GitHub, but the absence of a software licence means that no general permission to copy, modify or redistribute it has yet been granted. Public reuse requires confirmation of software authors and rights holders, contributor and institutional approval, selection of an explicit software licence, and compatibility review for reused libraries, upstream software, datasets and third-party support material. The package does not redistribute raw TEP or NGAFID data, model checkpoints or publisher-controlled publication files. Third-party Python libraries remain subject to their own licences. The optional external language-model interface must be configured with user-supplied environment variables and does not include a credential. The software is research decision support and is not certified to autonomously control safety-critical maintenance.

# 5. Scientific dissemination

## 5.1 Scientific promotion

### Has information about this software already been published?

**[当前建议选择]**

> Yes — the sanitized `v0.2.0` source code, standalone browser interface, Python plug-in and architecture documentation are publicly available on GitHub. The associated optimization manuscript does not yet have a verified public DOI.

如果该论文已经正式在线发表，应把本项改为 **Yes**，并填写正式出版记录。

### Is this software associated with one or more scientific publications?

**[选择 Yes，并逐项添加]**

1. Weikun Deng, Khanh T. P. Nguyen, Phuc Do and Kamal Medjaher. **Governable and interpretable deep reinforcement learning for industrial maintenance optimization.** Associated manuscript prepared for *Reliability Engineering & System Safety*. DOI/publication status: to be confirmed; do not invent an identifier.
2. Weikun Deng, Khanh T. P. Nguyen, Phuc Do and Kamal Medjaher (2026). **Cross scenarios interpretable quantification of maintenance action effects on system health via liquid Kolmogorov-Arnold operator based framework.** *Reliability Engineering & System Safety*, 276, 112898. DOI: `https://doi.org/10.1016/j.ress.2026.112898`. This is an upstream maintenance-impact publication linked to the optimization workflow.

# 保存前必须确认的项目级信息

1. `GMO-CODE` 是否作为最终短名；建议全名与论文标题保持一致。
2. 实际开发开始日期是否早于 `05/04/2026`。
3. `07/22/2026` 是否被正式认定为第一版发布日期。
4. 软件作者、贡献者及其具体角色。
5. 最终软件许可及机构审批。
6. 公开 forge、文档、CI 的真实 URL。
7. 软件存储库 DOI、目录标识符和 SWHID。
8. 维护优化论文的当前投稿/接收/出版状态和正式 DOI。
9. Python 和依赖的锁定版本，以及项目特定模块的发布方式。

# 当前代码包与表单内容的对应关系

- 35 个主 Python 模块：预测维护循环、动作可行性、成本/奖励账本、政策比较、Nash 稳定性、敏感性、图表和审计。
- 5 个 `tests/` 模块：回归、合同和稳定性验证。
- `Optimized_maintenance_2002_fullrun_latest.ipynb` 及其 Python 导出：统一维护优化研究工作流。
- `configs/`、YAML/JSON/CSV：配置、小型支持表和可审计结果。
- README、代码目录、来源清单、方法说明和审计报告：用户/开发者文档。
- 不包含 TEP/NGAFID 原始数据、模型权重、缓存、大型运行目录、notebook 输出、论文/PDF、凭据或个人本机绝对路径。
