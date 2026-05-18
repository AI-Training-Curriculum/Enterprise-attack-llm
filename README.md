# Enterprise-attack-llm-fine-tuning

Fine-tuned cybersecurity language model trained using MITRE ATT&CK® CTI data on Google Colab.

---

# Overview

This repository contains:

- fine-tuned model artifacts
- training notebooks
- preprocessing utilities
- cybersecurity-focused instruction tuning resources

The model was fine-tuned using the MITRE ATT&CK® Enterprise ATT&CK dataset to improve cybersecurity and threat intelligence understanding.

Training and experimentation were performed using Google Colab.

---

# Features

- Threat intelligence focused fine-tuning
- MITRE ATT&CK® technique awareness
- Enterprise ATT&CK mappings
- Cybersecurity instruction tuning
- Hugging Face Transformers compatible
- Google Colab training workflow
- Suitable for RAG and SOC assistant workflows

---

# Typical workflow:

> The dataset used in this project exceeds GitHub’s file size limits and is therefore not stored directly in this repository. The original dataset can be accessed from the official [MITRE CTI repository](https://github.com/mitre/cti?utm_source=chatgpt.com).
>
> To download the dataset, visit the repository and navigate to the `enterprise-attack` directory, which contains the ATT&CK STIX data files used in this project. Clone or download the repository locally before running the notebook.


- Upload ATT&CK dataset
- Preprocess STIX JSON
- Tokenize training samples
- Fine-tune base model
- Save/export checkpoints

---

# Repository Structure

```text
attack-cti-llm/
├── LICENSE
├── NOTICE
├── README.md
├── model/  # this folder contains the output of training e.g config.json, tokeniser.json etc
├── training/ # this contain everything use to create the model e.g notebooks
├── data/   # contains dataset use for training or processed version of it, JSONL training samples.
   └──raw/
   └── enterprise-attack.json
├── processed/
│   └── train.jsonl
└── dataset_info.json
└── requirements.txt

