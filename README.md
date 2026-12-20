# Detection, Evaluation & Mitigation of Language Artifacts in Legal NLI (COLIEE)

Master's thesis repository (Otto-von-Guericke University Magdeburg, 2023) investigating spurious language artifacts and dataset shortcuts in the [COLIEE](https://sites.ualberta.ca/~rabelo/COLIEE2024/) Legal Textual Entailment benchmark.

Full thesis: [Thesis.pdf](Thesis.pdf)

## Problem & Findings

Neural models trained on Legal Natural Language Inference (NLI) benchmarks often exploit superficial cues (such as contradiction words and lexical overlap) rather than legal reasoning. Mathematical artifact detection and adversarial evaluation in this study revealed hidden language artifacts causing **15–20% robustness drops** on Transformer models.

To address these failure modes, the repository pairs versioned Transformer evaluation runs with targeted data-augmentation mitigation and model interpretability checks.

## Experimental Workflow

```mermaid
flowchart LR
    Data["COLIEE Legal NLI\\nDataset"] --> Prep["Parsing & Preprocessing\\n(src/data scripts)"]
    Prep --> Detect["Statistical Artifact Detection\\n(src/detection)"]
    Detect --> Eval["Transformer Robustness &\\nAdversarial Evaluation (src/evaluation)"]
    Eval --> Mitigate["Data Augmentation Mitigation\\n& Validation (src/mitigation)"]
    Mitigate --> Interp["Model Interpretability\\n& Re-Evaluation"]
```

## Repository Layout

```text
Thesis.pdf                     Full MSc thesis PDF
src/
  data scripts/                Parsing, exploratory analysis, and preprocessing notebooks
  detection/                   Statistical language artifact detection notebooks
  evaluation/                  BERT/Transformer robustness runs, adversarial test set, interpretability, and results
  mitigation/                  Synthetic augmentation generation, validation, and combined datasets
  misc/                        Baseline BiLSTM NLI experiments
```

*Note: Raw COLIEE datasets are excluded due to benchmark licensing.*

## Companion Repositories

- [legal_text_retrieval_coliee](https://github.com/VenkateshDas/legal_text_retrieval_coliee) — Legal information retrieval on the Japanese Civil Code (TF-IDF, BM25, word embeddings, ML ranking)
- [nli_legal_test_coliee_ovgu](https://github.com/VenkateshDas/nli_legal_test_coliee_ovgu) — BiLSTM + Attention textual entailment models built from scratch in PyTorch
- [Attention-Classification](https://github.com/VenkateshDas/Attention-Classification) — Technical deep-dive on Attention mechanisms for text classification and NLI

## License

MIT — see [LICENSE](LICENSE).
