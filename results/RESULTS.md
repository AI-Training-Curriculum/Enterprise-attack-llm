# Evaluation results

ATT&CK release: `ATT&CK-v20.1`. Greedy decoding. Held-out split = 63 techniques from technique families that never appear in training or validation. Perplexity is over response tokens only. Fabricated-ID rate counts distinct IDs per answer. Held-out `detection` recall is 0 by construction: each detection strategy belongs to one technique, so no held-out DET ID is ever seen in training.

## held-out techniques (test)

| Model | Perplexity | Fabricated-ID rate |
|---|---|---|
| fine-tuned | 15.81 | 0.0% (255 IDs emitted) |
| base (untuned) | 50.81 | n/a (0 IDs emitted) |

| Task | Metric | fine-tuned | base (untuned) |
|---|---|---|---|
| classify (n=63) | exact_match | 0.810 | 0.000 |
| classify (n=63) | set_f1 | 0.810 | 0.000 |
| detection (n=63) | id_f1 | 0.000 | 0.000 |
| detection (n=63) | id_recall | 0.000 | 0.000 |
| mitigations (n=47) | id_f1 | 0.261 | 0.000 |
| mitigations (n=47) | id_recall | 0.331 | 0.000 |
| name (n=63) | exact_match | 0.016 | 0.000 |
| tactic (n=63) | exact_match | 0.302 | 0.000 |
| tactic (n=63) | set_f1 | 0.302 | 0.000 |

Constant-answer reference (no model; a model should beat these):

| Constant answer | Task | set_f1 | exact_match |
|---|---|---|---|
| always 'Stealth' (most common in train) | classify | 0.048 | 0.048 |
| always 'Stealth' (most common in train) | tactic | 0.048 | 0.048 |
| always every tactic | classify | 0.158 | 0.000 |
| always every tactic | tactic | 0.158 | 0.000 |

## seen techniques (train sample)

| Model | Perplexity | Fabricated-ID rate |
|---|---|---|
| fine-tuned | 7.56 | 0.0% (180 IDs emitted) |
| base (untuned) | 50.55 | n/a (0 IDs emitted) |

| Task | Metric | fine-tuned | base (untuned) |
|---|---|---|---|
| classify (n=40) | exact_match | 0.825 | 0.000 |
| classify (n=40) | set_f1 | 0.908 | 0.000 |
| detection (n=40) | id_f1 | 0.000 | 0.000 |
| detection (n=40) | id_recall | 0.000 | 0.000 |
| mitigations (n=40) | id_f1 | 0.253 | 0.000 |
| mitigations (n=40) | id_recall | 0.298 | 0.000 |
| name (n=40) | exact_match | 0.000 | 0.000 |
| tactic (n=40) | exact_match | 0.500 | 0.000 |
| tactic (n=40) | set_f1 | 0.533 | 0.000 |

Constant-answer reference (no model; a model should beat these):

| Constant answer | Task | set_f1 | exact_match |
|---|---|---|---|
| always 'Stealth' (most common in train) | classify | 0.217 | 0.100 |
| always 'Stealth' (most common in train) | tactic | 0.217 | 0.200 |
| always every tactic | classify | 0.157 | 0.000 |
| always every tactic | tactic | 0.136 | 0.000 |
