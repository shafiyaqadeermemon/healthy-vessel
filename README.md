# From Healthy to Diseased: coronary plaque detection with a learned healthy-vessel reference

Code for the article *“From Healthy to Diseased: A Learning-Based Framework for Coronary Plaque Detection and Localization in CT Angiography”* by Shafiya Qadeer Memon, Sania Bhatti, Muhammad Moazzam Jawaid and Gulzar Usman (Journal of Imaging, MDPI).

A 2D network trained only on lesion-free cross-sections predicts the healthy appearance of each coronary cross-section from its neighbours along the centreline (3–6 mm on either side). The deviation between the measured and the predicted healthy vessel is used (i) as features for plaque detection, type classification and extent (gradient boosting, hysteresis), and (ii) as a learned reference diameter for stenosis grading, which is compared with QCA.

## Data

The data are not included in this repository.

| Dataset | Use | Access |
|---|---|---|
| Rotterdam Coronary Artery Algorithm Evaluation Framework (18 CCTA scans, centrelines, lesion annotations, QCA) | development, 3-fold patient-level cross-validation | on request from the framework organisers |
| ImageCAS / ImageCAS-X | external test (120 scans) | public (Kaggle dataset `xiaoweixumedicalai/imagecas`) |

## Repository structure

| Folder | Content | Runs on |
|---|---|---|
| `code/0_segmentation/` | 3D U-Net that gives the lumen and calcium probabilities (Section 2.2 of the article); writes the patient folds used by all later steps | Google Colab, GPU |
| `code/1_main_runs/` | the seven main runs, in order: healthy-vessel network v1 and v2 (context, second pass), classifiers and masked reference, feature ablation, extended experiments (extent, SHAP, statistics), plaque boundary refinement (M0–M2), boundary models v2 (M3–M5) | Google Colab, GPU |
| `code/2_external/` | ImageCAS-X download (`download_imagecasx.py`, official file list in `filelist/`) and `paper2_core.py`, the shared library that also runs the external test | Google Colab, GPU |
| `code/3_exports/` | export of centreline coordinates, cross-sections and lumen measures for the figures | Google Colab |
| `code/4_figures/` | all manuscript figures and Tables 6–7 from the result tables | local Python |
| `code/5_revision/` | analyses added during peer review (see below) | Colab (first two), local Python (last three) |

## Running the Colab scripts

1. Put the Rotterdam data zip (`rotterdam centreline.zip`) in Google Drive (`MyDrive`).
2. Open a Colab notebook with a GPU runtime, paste a script into one cell and run it. Every script mounts Google Drive, reads its inputs from `MyDrive` and writes its results and a zip file to a folder in `MyDrive`.
3. Order: `0_segmentation` → `1_main_runs/01` … `07` → `2_external/download_imagecasx.py` → `2_external/paper2_core.py`.

All thresholds, cut-offs and model settings are chosen on the training patients of each outer fold (inner cross-validation where needed); the test patients of a fold are never used for any choice.

## Revision analyses (`code/5_revision/`)

| Script | What it does |
|---|---|
| `revision_experiments_C1_C2_C3.py` | C1: segmentation perturbations (thinner, thicker lumen, 2 mm gaps); C2: alternative definitions of healthy training data (strict, mild, all); C3: single-seed runs of M2 and M5. Needs `paper2_core.py`, `06_plaque_boundary_refinement.py` and `07_plaque_boundary_models_v2.py` in Google Drive. |
| `external_120_scans.py` | random, pre-specified sample of 100 additional ImageCAS-X scans (50 with, 50 without disease; seed 20261205) and the external test on all 120 scans |
| `revision_statistics.py` | operating points, PR curves, GEE and linear mixed models, confidence intervals, CAD-RADS 3/4A, per-vendor results, leave-one-patient-out, repeated cross-validation, collinearity, grouped permutation importance per fold. Environment variables `NB` (bootstrap samples, default 2000) and `NREP` (repeats, default 20) |
| `table3_ci_all_feature_sets.py` | Colab: re-evaluates the published cross-fitted features for all five feature sets and gives Table 3 with patient-bootstrap 95% CIs (checks every value against the article) |
| `figure11_external_120.py` | revised Figure 11 (external test, 120 scans) |
| `dice_mixed_model_vs_M1.py` | lesion Dice of M0, M2–M5 against M1 in a linear mixed model |
| `external_120_analysis.py` | scan-bootstrap confidence intervals of the external endpoints and results by image quality |

The three local scripts read the result tables in `source_data/` and `revision_results/` (placed next to `code/`) and write to `revision_outputs/`.

## Local figure scripts

```
pip install -r requirements.txt
cd code/4_figures
python paper2_figures.py
```

Figures are written to `regenerated_figures/`. `paper2_figure_method_steps.py` and `paper2_figure_xsections.py` additionally need `source_data/cross_sections.npz`, which contains image data and is not distributed.

| Manuscript | Script |
|---|---|
| Figure 1 | `paper2_figure1_pipeline.py` |
| Figure 2 | `paper2_figure_method_steps.py` |
| Figure 3 | `paper2_figure_xsections.py` |
| Figures 4, 6, 8, 9 | `paper2_figures.py` |
| Figure 5 | `paper2_forest.py` |
| Figure 7 | `paper2_figure6_3d.py` |
| Figure 10 | `paper2_figure_3d_stenosis.py` |
| Figure 11 | `../5_revision/figure11_external_120.py` (120 scans; `paper2_figure_external.py` = original 20 scans) |
| Graphical abstract | `paper2_graphical_abstract.py` |
| Tables 6–7 | `stenosis_window_hybrid_vendor.py` |

## Requirements

Python 3.10 or later; see `requirements.txt`. Google Colab provides most packages; the scripts install the remaining ones where needed.

## Data protection

No images, annotations or results derived from the Rotterdam data are included, because their redistribution requires the permission of the data providers. Never commit a `kaggle.json` file: the download script reads it from your own Google Drive at run time.

## Licence and citation

MIT licence (see `LICENSE`). If you use this code, please cite the article (see `CITATION.cff`).
