# Detection, Evaluation & Mitigation of Language Artifacts in Legal NLI (COLIEE)

Master's thesis repository (Otto-von-Guericke University Magdeburg, 2023) investigating spurious language artifacts and dataset shortcuts in the [COLIEE](https://sites.ualberta.ca/~rabelo/COLIEE2024/) Task 4 Legal Textual Entailment benchmark (2018–2022).

Full thesis: [Thesis.pdf](Thesis.pdf)

## Evaluation Scope & Key Findings

Neural models trained on Legal Natural Language Inference (NLI) benchmarks often exploit superficial cues instead of legal reasoning. This study evaluates **5 Transformer architectures** (`BERT Base`, `LegalBERT`, `RoBERTa Base`, `DeBERTa V3 Base`, `ELECTRA Base`) across **3 random seeds** (`42, 66, 5`) against **5 artifact types**: annotation artifacts, sentence length, word overlap, contradiction words, and subsequence heuristics.

| Experiment / Artifact | Model / Split | Verified Result (Thesis.pdf / Notebooks) |
| --- | --- | --- |
| Baseline reference | Majority Baseline (COLIEE 2018) | `0.4655` accuracy |
| Standard benchmark | BERT Base MNLI full-context (2018–2022) | `0.5524–0.6322` accuracy (`NO FEATURE`) |
| Contradiction-word shift | DeBERTa V3 Base standard vs adversarial (2018–2022) | `0.68–0.73` peak standard vs `0.58–0.61` adversarial |
| Word-overlap shift | DeBERTa V3 Base standard vs adversarial (2018–2022) | `0.59–0.67` across normal and adversarial splits |
| Data-augmentation mitigation | BERT Base, LegalBERT, ELECTRA Base (Ch. 6.3) | Improves adversarial robustness; modest standard-set accuracy trade-off when spurious cues are removed |

*Note: Across full-context configurations and artifact categories analyzed in the thesis, shortcut reliance produces up to **15–20% robustness drops** under adversarial shifts. Exact per-year breakdowns and standard errors appear in Chapter 6 of [Thesis.pdf](Thesis.pdf).*

## Experimental Workflow

```mermaid
flowchart LR
    Data["COLIEE Task 4\n(2018–2022)"] --> Detect["Artifact Detection\n(5 Heuristic Types)"]
    Detect --> Eval["Robustness Eval\n(5 Transformers, 3 Seeds)"]
    Eval --> Mitigate["Data Augmentation\n(Mitigation & Validation)"]
    Mitigate --> Interp["Interpretability &\nRe-Evaluation"]
```

## Repository Layout

```text
Thesis.pdf            Full MSc thesis PDF (173 pages)
src/
  README.md           Notebook index and directory notes
  data scripts/       Parsing, EDA, and preprocessing notebooks
  detection/          COLIEE, MNLI, and SNLI artifact detection
  evaluation/         Transformer runs, adversarial tests,
                      interpretability, and result plots
  mitigation/         Augmentation generation, validation,
                      and combined debiased datasets
  misc/               Baseline BiLSTM NLI experiments
```

*Raw COLIEE datasets are excluded due to benchmark licensing.*

## Companion Repositories

- [legal_text_retrieval_coliee](https://github.com/VenkateshDas/legal_text_retrieval_coliee) — Legal statute retrieval on the Japanese Civil Code (TF-IDF, BM25, embeddings, DistilBERT)
- [nli_legal_test_coliee_ovgu](https://github.com/VenkateshDas/nli_legal_test_coliee_ovgu) — BiLSTM + Attention textual entailment built from scratch
- [Attention-Classification](https://github.com/VenkateshDas/Attention-Classification) — Technical deep-dive on Attention mechanisms for NLI

## License

MIT — see [LICENSE](LICENSE).
