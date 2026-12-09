# 28-day mortality prediction in ICU patients with cancer and delirium (MIMIC-IV v3.1)

Code and aggregate results for the article *Predicting 28-day mortality in ICU patients with cancer and delirium: an interpretable machine learning model with temporal and multicentre external validation* (DOI added on publication).
The analysis follows TRIPOD+AI (Collins et al., BMJ 2024;385:e078378).

## What is in this repository
| Folder | Content |
|---|---|
| `notebooks/` | The five analysis notebooks (NB5 = external validation), in run order (outputs removed) |
| `src/` | Helper modules imported by the notebooks (`v2_*.py`) |
| `results/` | Aggregate result tables: paper tables (`tables/`), NB3 test/CV summaries (`nb3/`), verification reports (`verification/`) |
| `figures/` | Result figures produced by the notebooks (300-dpi PNG + vector PDF); see the figure map below |
| `paper_figures/` | Editable draw.io sources and PDFs of the three diagrams in the article (Figs. 1-3) |

Pipeline: **NB1** cohort (cancer + delirium, first ICU stay, alive and in ICU at 24 h; 2,777 patients) ->
**NB2** first-24-h features incl. the TPIFE temporal framework (391 candidates) ->
**NB3** training-only preparation, stability SHAP-RFE feature selection, Optuna tuning, nested 5x5
cross-validation, pre-specified model choice (Soft-Voting XGBoost + random forest + CatBoost, isotonic
calibration, Cross Venn-Abers uncertainty), locked thresholds/risk tiers, one-time test evaluation on a random
80/20 split and a temporal split (<=2017 / >2017) ->
**NB4** figures, tables, SHAP explanations, risk tiers, subgroup/fairness analysis, sample size (Riley),
three independent verification passes.

NB1 and NB2 are the complete working record and also contain earlier, superseded steps; the final pipeline is
the one that writes to the `*_v2` folders (`data/processed_v2/`, `models_v2/`, `figures_v2/`). Individual record
identifiers typed into superseded spot-check cells have been replaced by `REDACTED_ID_<k>` (those cells are not
part of the final pipeline).

## Data access
No MIMIC data are included. MIMIC-IV v3.1 is available to credentialed users from PhysioNet
(https://physionet.org/content/mimiciv/) after completing the required training and signing the data use agreement.
Place the raw `.csv.gz` files in `data/raw/` and run the notebooks in order from the `notebooks/` folder
(copy `src/*.py` next to the notebooks). Outputs are written to `data/processed_v2/`, `models_v2/`, `figures_v2/`.

## Trained models
The trained model files are not posted publicly because they were fitted on credentialed patient data.
Everything needed to rebuild them exactly is here: the code, the selected features
(`results/nb3/selected_features_*.csv`), the tuned hyperparameters (`results/nb3/tuning_*.json`,
`results/tables/S6_hyperparameters.csv`), fixed random seeds, and the locked decision threshold and risk-tier
cut-offs (`results/nb3/locked_rules_*.json`). Credentialed MIMIC-IV users may request the fitted model files
from the authors.

## Environment
Python 3.13.9; exact package versions in `requirements.txt`.

## Licence
Code: MIT (see `LICENSE`). Use of MIMIC-IV data is governed by the PhysioNet credentialed data use agreement.

## Notebook 5 - external validation in eICU-CRD v2.0
`notebooks/NB5_eICU_external_validation.ipynb` applies the frozen MIMIC-IV models, unchanged, to adults with cancer and
delirium in the eICU Collaborative Research Database v2.0 (208 US hospitals; 399 patients from 64 hospitals analysed).
Order of work, each step fingerprinted and time-stamped (`results/nb5/*.json`): analysis plan locked -> comorbidity
harmonisation amendment logged -> predictions locked -> outcome opened once -> evaluation -> independent verification
(`results/nb5/verification/`, 71 checks passed). Aggregate results are in `results/nb5/`, figures in `figures/nb5/`.
No eICU data are included; eICU-CRD v2.0 requires your own credentialed PhysioNet access
(https://doi.org/10.13026/C2WM1R). Place the files in `data/eicu.nosync/eicu-collaborative-research-database-2.0/`.

## Figure map (repository file -> article)
| Repository file | Article |
|---|---|
| `paper_figures/Fig1_study_flow` (`figures/fig1_flow_diagram` = same counts) | Fig. 1 |
| `paper_figures/Fig2_workflow` | Fig. 2 |
| `paper_figures/Fig3_TPIFE` (synthetic illustrative trace, no patient data) | Fig. 3 |
| `figures/fig2_roc_pr` | Fig. 4 |
| `figures/fig3_calibration` | Fig. 5 |
| `figures/fig7_risk_tiers_uncertainty` | Fig. 6 |
| `figures/fig5_shap` | Fig. 7 |
| `figures/nb5/fig_eicu_external_validation` | Fig. 8 |
| `figures/fig4_decision_curve` | Supplementary Fig. S1 |
| `figures/fig6_dependence_pdp` | Supplementary Fig. S2 |
| `figures/figS2_shap_temporal` | Supplementary Fig. S3 |
| `figures/fig8_subgroups_forest` | Supplementary Fig. S4 |
| `figures/figS3_gcs_paradox` | Supplementary Fig. S5 |
| `figures/nb5/figS_eicu_decision_curve_recalibration` | Supplementary Fig. S6 |

The `.drawio` files open in draw.io (https://app.diagrams.net or the desktop app).
