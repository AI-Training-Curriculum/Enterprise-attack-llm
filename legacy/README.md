# v1 notebooks (kept for history)

These are the original Colab experiments (DistilGPT2, 709 technique descriptions, 2 / 5 / 10 epochs).
They are **superseded by the `attack_llm/` package** and are not maintained. Known limitations, all
addressed in v2:

| v1 | v2 |
|---|---|
| Perplexity (8.24 vs 41.31) hard-coded in a markdown cell and measured on training samples | Held-out split by technique family; perplexity computed by `evaluate.py` over response tokens only |
| `labels = input_ids` after padding to 256 with pad = EOS, so loss was also scored on padding | Prompt and padding tokens masked with `-100`; dynamic padding |
| Trained on technique descriptions only, but evaluated on mitigation and data-source prompts | Training samples for mitigations and detections built from STIX relationship objects |
| `wget .../master/...` (moving target) | ATT&CK release pinned (`ATT&CK-v20.1`) |
| No seed, no validation set, fixed learning rate | Seeded; per-epoch validation; linear warm-up/decay; best-epoch checkpoint; early stopping |
| Weights not saved (Colab `sample_data`) | `train.py` saves the best checkpoint; Colab notebook can push to the Hugging Face Hub |

`Model_3_10epochs/config_files/` holds the config and tokenizer files that were originally committed.
`v1_data/` holds the v1 notes on the dataset source and the notebook list (`Dataset`, `samples`).
