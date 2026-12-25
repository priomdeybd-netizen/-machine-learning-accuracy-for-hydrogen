# CALIBER-H2

[![DOI](https://zenodo.org/badge/github/1485836151.svg)](https://doi.org/10.5281/zenodo.24891859)

Archived at Zenodo: release V1.0.3 (notebook version 1.1.0), DOI [10.5281/zenodo.25567075](https://doi.org/10.5281/zenodo.25567075); all versions: [10.5281/zenodo.24891859](https://doi.org/10.5281/zenodo.24891859).

Code and results for the manuscript

**Random splits overstate machine-learning accuracy for hydrogen, oxygen and hydroxyl adsorption on intermetallics: calibrated uncertainty and a data audit**
Priom Dey, Department of Chemistry, Shahjalal University of Science and Technology, Sylhet, Bangladesh.

## What it does
Starting from an open DFT data set of H, O and OH adsorption energies on pure metals and binary intermetallics (Martinez-Alonso et al., Zenodo 10.5281/zenodo.10364546), the notebook

1. compares **random**, **leave-material-out** and **leave-element-out** validation of gradient-boosted models,
2. adds **cross-conformal prediction intervals** with whole materials held out,
3. computes **SHAP** explanations,
4. **audits** the DFT entries for implausible values,
5. screens the authors' candidate table for Pt(111)-like binding and compares it with their random forest,
6. checks that the validation gap holds for other model families, repeated splits, a bootstrap over materials, and shows a learning curve,
7. (version 1.1.0) shows how the gap depends on the number of entries per material, tests the conditional coverage of the intervals and CV+, the sensitivity of the audit and a scaling-relation check, nested hyperparameter tuning, and a three-model comparison of the candidates with empirical window probabilities.

**Release V1.0.3 (notebook version 1.1.0)** is the version described in the revised manuscript; release V1.0.0 accompanied the first submission.

## Quick start (Google Colab)
Open `notebooks/CALIBER_H2_v1.1.0.ipynb` in Colab (if you uploaded the files to the repository root, drop `notebooks/` from the link: https://colab.research.google.com/github/priomdeybd-netizen/-machine-learning-accuracy-for-hydrogen/blob/main/notebooks/CALIBER_H2_v1.1.0.ipynb) and choose Runtime > Run all. It takes about 30–60 minutes (section 10 is the longest; set `QUICK = True` there for a fast test), needs no API key, and downloads `caliber_outputs.zip` at the end.

Locally: `pip install -r requirements.txt`, then run `src/caliber_h2.py` (it expects the data files in `data/`, or downloads them).

## Main results (see `results/metrics.json`)
| Mean absolute error (eV) | H | O/OH |
|---|---|---|
| Random 5-fold | 0.112 | 0.187 |
| Leave-material-out | 0.190 | 0.400 |
| Leave-element-out | 0.203 | 0.436 |

Cross-conformal 90% half-widths on cleaned data: 0.37 / 0.40 eV (H, near / far) and 0.59 / 0.74 eV (O/OH). 51 DFT entries are flagged.

## Limits
The data are metals and intermetallics from one DFT set-up. The model's uncertainty is larger than the windows used to call a binding energy Pt-like, so the candidate lists are hypotheses for DFT verification, not confirmed catalysts. No absolute OER overpotentials are claimed.

## Data and licence
Code: MIT (see `LICENSE`). The data are not redistributed here; they are CC BY 4.0 at Zenodo. Please cite both this repository (`CITATION.cff`) and the data paper.

## Use of AI
Generative AI (Anthropic's Claude) helped write the first draft of the code. The author ran, checked and takes responsibility for the code and results.
