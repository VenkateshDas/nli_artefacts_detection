# Source Notebooks Index

Experimental notebooks for the MSc thesis on detecting, evaluating, and mitigating language artifacts in COLIEE Task 4 legal textual entailment.

## Directories

- `data scripts/` — Dataset parsing (`data_parse.ipynb`), exploratory analysis (`data_analysis.ipynb`), and preprocessing (`data_preprocess.ipynb`).
- `detection/` — Statistical artifact detection on COLIEE (`coliee_artefacts_detection.ipynb`), plus reference checks on SNLI and MNLI (`misc/`).
- `evaluation/` — Fine-tuning and robustness runs for BERT-family models (`Auto_X01_*`, `Auto_X02_*`), adversarial inference (`adversarial test set/`), interpretability (`model interpretability/`), and results visualization (`results/`).
- `mitigation/` — Data augmentation generation, validation, and combined debiased dataset construction for contradiction-word and word-overlap artifacts.
- `misc/` — Baseline BiLSTM NLI experiments (`BiLSTM_NLI_models.ipynb`).
