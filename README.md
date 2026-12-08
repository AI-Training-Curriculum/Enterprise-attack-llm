# Enterprise-attack-llm

Fine-tuning a small language model (DistilGPT2) on the MITRE ATT&CK® Enterprise matrix, with an evaluation
designed to show what fine-tuning on a knowledge base does and does not buy you.

[![tests](https://github.com/AI-Training-Curriculum/Enterprise-attack-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/AI-Training-Curriculum/Enterprise-attack-llm/actions/workflows/ci.yml)

**Short version:** a reproducible pipeline (pinned ATT&CK release → instruction data → fine-tune → held-out
evaluation), plus an honest answer to "can a small fine-tuned model be trusted as an ATT&CK reference?"
The evaluation deliberately counts *fabricated technique/mitigation IDs*, because in security use a
confident wrong ID is worse than no answer.

> **Not a SOC tool.** Generated text can contain invented details. For lookups, query the STIX data (or use
> retrieval over it) rather than a generative model. See [MODEL_CARD.md](MODEL_CARD.md).

## What it does

```
mitre/cti  ──►  data.py  ──►  train.py  ──►  evaluate.py  ──►  results/RESULTS.md
(ATT&CK-v20.1)   6 task types    masked loss     fine-tuned vs base,
                 split by         val-based       held-out vs seen
                 technique family checkpointing   techniques
```

**Six tasks**, all generated from the STIX bundle (including its *relationship* objects):

| Task | Prompt | Answer | Generalisable from the prompt? |
|---|---|---|---|
| `explain` | Explain technique T1566 (Phishing) | description | no (recall) |
| `name` | What is the name of T1566? | Phishing | no (recall) |
| `tactic` | Which tactics does T1566 (Phishing) belong to? | Initial Access | partly |
| `mitigations` | Which mitigations apply to T1566 (Phishing)? | `M1049: Antivirus/Antimalware` … | no (recall) |
| `detection` | Which detection strategies cover T1566 (Phishing)? | `DET…: …` | no (recall) |
| `classify` | *(description text)* Which tactics does this technique belong to? | tactic list | **yes** — tests generalisation |

**Evaluation design**

- **Split by technique family.** A technique and its sub-techniques always land in the same split
  (`T1059` and `T1059.003` together), so held-out results are not leaked through near-duplicate text.
- **Two evaluation sets.** *Seen* techniques measure memorisation (is the model a usable knowledge store?).
  *Held-out* techniques measure generalisation (only `classify`, and perplexity, can reasonably improve).
- **Task metrics** by greedy decoding: exact match (name), set-F1 (tactics), ID-set F1/recall
  (mitigations, detections), and the **fabricated-ID rate**, the share of distinct `T####` / `M####` /
  `DET####` identifiers in each answer that do not exist in the pinned release. IDs are counted once per
  answer, so a model that repeats one valid ID cannot hide its fabrications.
- **Shortcut baselines.** Tactic set-F1 rewards listing every tactic, so `RESULTS.md` also scores two constant
  answers (the most common tactic; every tactic). A model has to beat these to show it learned anything.
- **Held-out detection recall is 0 by construction.** Each detection strategy (`DET####`) belongs to exactly one
  technique, so no held-out detection ID appears in training. On held-out techniques that row measures
  fabrication only.
- **Perplexity** is computed over response tokens only (including the closing end-of-text token), pooled
  token-weighted across all tasks in the split, so long `explain` answers dominate it. It is *not* comparable
  to the v1 numbers.
- Compared against the untuned base model on identical prompts.

## Results

Setup: ATT&CK v20.1, DistilGPT2, seed 42, one run on a Colab T4 (~21 min). Training stopped early;
the best epoch (5) was kept. The test split is 63 techniques from families never seen in training or
validation. Full tables, including seen-technique results and constant-answer baselines:
[`results/RESULTS.md`](results/RESULTS.md).

| Test metric (n = 63 unless noted) | Fine-tuned | Untuned base | Constant-answer baseline |
|---|---|---|---|
| Perplexity, held-out techniques | 15.81 | 50.81 | n/a |
| Perplexity, seen techniques | 7.56 | 50.55 | n/a |
| `classify`: description → tactics (exact match) | **0.81** | 0.00 | 0.05 (most common tactic), 0.16 F1 (all tactics) |
| `tactic`: ID + name → tactics (exact match) | 0.30 | 0.00 | 0.05, 0.16 F1 |
| `mitigations`: ID recall / F1 (n = 47) | 0.33 / 0.26 | 0.00 | not measured |
| `name`: technique name from ID (exact match) | 0.016 | 0.00 | n/a |
| `detection`: ID recall | 0.00 | 0.00 | 0 by construction |

**What this shows**
- Fine-tuning generalises on a task whose answer can be inferred from the prompt: it classified 81% of
  unseen techniques into the right tactic from the description alone.
- It does not work as a lookup table. Names recalled from IDs were 1.6% (held-out) and 0% (seen), and
  detection IDs 0%. Retrieval over the STIX data is the right tool for ATT&CK reference.
- The 0% fabricated-ID rate only means every emitted ID exists in ATT&CK. Mitigation and detection IDs
  are densely numbered, so existence is a weak test; most emitted IDs were attached to the wrong
  technique (mitigation F1 0.26, detection recall 0).

**Caveats:** 63 test techniques give roughly ±10 percentage points; single seed; the untuned base
model scores 0 partly because it does not produce the answer format at all; mitigation scores on seen
and held-out techniques are about equal (0.25 vs 0.26 F1), which suggests a frequency prior rather than
technique-specific recall (no mitigation baseline yet).

## Reproduce

```bash
pip install -r requirements.txt
python -m attack_llm.data                                   # downloads ATT&CK v20.1, writes data/processed/{train,val,test}.jsonl
python -m attack_llm.train    --out outputs/run --epochs 8  # GPU strongly recommended
python -m attack_llm.evaluate --model outputs/run/best      # writes results/RESULTS.md
python -m attack_llm.demo T1566 --model outputs/run/best --task mitigations
```

Or open [`notebooks/colab_quickstart.ipynb`](notebooks/colab_quickstart.ipynb) (Colab → Runtime → T4 GPU).

Tests (no network, no GPU, about a minute on CPU, mostly importing torch): `pip install -r requirements-dev.txt && pytest`. They cover STIX parsing,
the leakage-free split, metric functions, loss masking, and an end-to-end train → evaluate run on a tiny
random model (`attack_llm/smoke.py`).

## Repository layout

```
attack_llm/   data.py · modeling.py · train.py · evaluate.py · metrics.py · demo.py · smoke.py
tests/        pytest suite (runs in CI)
notebooks/    Colab quickstart
results/      evaluation output (generated)
legacy/       v1 notebooks, kept for history, with a list of what v2 fixed
MODEL_CARD.md intended use, data, evaluation, limitations
```

## Design notes / what changed from v1

v1 (see [`legacy/`](legacy/)) reported perplexity 8.24 vs 41.31, but the figure was typed into a markdown cell
and measured on training samples. It also scored the loss on padding tokens, never held anything out, and was
tested on mitigation and data-source prompts that its training data didn't contain. v2 fixes each of those; the
table in [`legacy/README.md`](legacy/README.md) lists them.

Choices worth knowing about:

- **Pinned release** (`ATT&CK-v20.1`) instead of `master`, so results are reproducible. This release includes the
  *Stealth* and *Defense Impairment* tactics and *detection strategies* (`DET####`), which the pipeline uses.
- **Response-only loss + dynamic padding** instead of `labels = input_ids` on padded batches.
- **Validation-driven checkpointing** with early stopping; seed, arguments and library versions are written
  to `train_summary.json`.
- **No mixed precision, no PEFT.** At 82M parameters full fine-tuning in fp32 fits a free Colab GPU; adding
  LoRA would only complicate a project whose point is evaluation.

## Limitations and next steps

- DistilGPT2 has a 1024-token context and little world knowledge; descriptions longer than `--max-len` are
  truncated (the count is logged).
- Single seed, single split. Variance across seeds is not measured.
- Natural next step: a retrieval baseline (BM25 or embeddings over the STIX text) evaluated on the same
  tasks, to quantify the gap between "fine-tuned" and "grounded" answers.

## Data, licence and attribution

Training data is derived from [MITRE ATT&CK®](https://attack.mitre.org/) (© The MITRE Corporation; used under the
[ATT&CK terms of use](https://attack.mitre.org/resources/legal-and-branding/terms-of-use/)). ATT&CK® is a
registered trademark of MITRE; no affiliation or endorsement is implied. The data is downloaded at build time
and not redistributed here. Base model: [`distilgpt2`](https://huggingface.co/distilgpt2) (Apache-2.0).
Code: see [LICENSE](LICENSE) and [NOTICE](NOTICE).
