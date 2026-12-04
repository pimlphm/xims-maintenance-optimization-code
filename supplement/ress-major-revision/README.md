# Supplementary material for the RESS major revision

This supplement accompanies *Governable and interpretable deep reinforcement learning for industrial maintenance optimization*. It documents the equations, experimental controls, and supporting results behind the study.

[Open the supplementary PDF](Supplementary%20Material.pdf) · [Find an equation](FORMULA_INDEX.md)

| Section | Content | PDF page |
| --- | --- | ---: |
| S1 | Complete formula reference and derivations | 2 |
| S2 | Simulation inputs, training protocol, instruction scoring, and case settings | 19 |
| S3 | Submitted benchmark and maintenance records with their original scoring definitions | 32 |
| S4.1 | Matched benchmarks and operating risk | 45 |
| S4.2 | Management instruction interpretation and authorized weight calibration | 49 |
| S4.3 | Component ablations and request filtering | 54 |
| S4.4 | Preference reweighting and request credit | 61 |
| S4.5 | Protective stopping, sensitivity, and maintenance resilience | 65 |
| S4.6 | Case 2 service recovery scoring | 73 |

The [results directory](results/) includes aggregate numerical sources for the common-information benchmark and the controlled resource coordination and preference-change experiments. The other comparisons are given with their figures and tabulated outcomes in the supplementary PDF. Outcomes in S3 use the submitted score. Outcomes in S4 use the matched simulations and accounting described alongside each experiment.

The [LaTeX directory](latex/) contains the PDF source and the required assets. From that directory, run `pdflatex supplement`, `bibtex supplement`, and `pdflatex supplement` twice.
