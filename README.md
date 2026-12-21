# Effect of the Focal Loss Focusing Parameter on ResNet50 Performance in Imbalanced Multiclass Plastic Waste Classification

Code and results for the manuscript submitted to *Teknika*.

Three-class plastic waste classification (bottle, cup, plastic bag) with a two-stage transfer-learning ResNet50. The study compares focal loss with gamma in {0, 1, 2, 3, 5} under four alpha settings (none, class-balanced beta = 0.99 and 0.999, inverse frequency), three imbalance ratios, and two protocols, with five seeds, macro-F1, paired t-tests, and Holm correction (136 runs in total).

## Notebooks (Kaggle, public)

| Part of the study | Notebook |
|---|---|
| Protocol A (public data, scenarios E0-E5, main ratio) | https://www.kaggle.com/code/apaansih123/tesis-dwi-rr-run-protokol-a-baru |
| Protocol B (public + field photographs, exploratory) | https://www.kaggle.com/code/apaansih123/tesis-dwi-rr-run-protokol-b-true |
| Heavier imbalance ratios and additional seeds | https://www.kaggle.com/code/apaansih123/rasio-berat-dan-seed-tambahan-ada-di-sini |
| Alpha study, F1-F2 (version 1) and G1-G2 (version 2) | https://www.kaggle.com/code/apaansih123/run-alpha-study |
| Alpha study, F3-F4 (version 1) and G3-G4 (version 2) | https://www.kaggle.com/code/zahrainazahraina/alpha-study-f3-f4-zahraina |

## Scenarios

- E0: gamma = 0, inverse-frequency alpha (control). E1: plain cross-entropy (no alpha).
- E2-E5: focal loss, gamma = 1, 2, 3, 5, inverse-frequency alpha.
- F1-F4: focal loss without alpha, gamma = 1, 2, 3, 5.
- G1-G4: class-balanced weights (beta = 0.99 / 0.999) with gamma = 0 or 2.

Seeds 42-46 (main ratio); three seeds at the 50:35:1 ratio.

## Data

Public images come from TrashBox and TACO (a 1,000-image subset, split 700/150/150). Please obtain them from the original sources and follow their licences. The field photographs (Bank Sampah Bersinar, Bandung) are not redistributed and are available from the corresponding author on reasonable request.

## Reproducing

Open a notebook on Kaggle, attach the dataset, enable GPU, and run all cells. Per-run results are saved as JSON/CSV in the notebook output folder.

## Licence

MIT (code). Datasets keep their original licences.
