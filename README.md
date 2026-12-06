# CALIBER-H2

Code and results for the manuscript

**Random splits overstate machine-learning accuracy for hydrogen, oxygen and hydroxyl adsorption on intermetallics: calibrated uncertainty and a data audit**
Priom Dey, Avro Talukder and Yuvraj Roy, Department of Chemistry, Shahjalal University of Science and Technology, Sylhet, Bangladesh.

## What it does
Starting from an open DFT data set of H, O and OH adsorption energies on pure metals and binary intermetallics (Martinez-Alonso et al., Zenodo 10.5281/zenodo.10364546), the notebook

1. compares **random**, **leave-material-out** and **leave-element-out** validation of gradient-boosted models,
2. adds **cross-conformal prediction intervals** with whole materials held out,
3. computes **SHAP** explanations,
4. **audits** the DFT entries for implausible values,
5. screens the authors' candidate table for Pt(111)-like binding and compares it with their random forest,
6. checks that the validation gap holds for other model families, repeated splits, a bootstrap over materials, and shows a learning curve.

## Quick start (Google Colab)
Open `notebooks/CALIBER_H2_FINAL.ipynb` in Colab (https://colab.research.google.com/github/<GITHUB-USERNAME>/caliber-h2/blob/main/notebooks/CALIBER_H2_FINAL.ipynb) and choose Runtime > Run all. It takes a few minutes, needs no API key, and downloads `caliber_outputs.zip` at the end.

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
Generative AI (Anthropic's Claude) helped write the first draft of the code. The authors ran, checked and take responsibility for the code and results.
