"""Tokenisation, loss masking and perplexity for causal-LM fine-tuning."""
from __future__ import annotations

import math

import torch
from torch.utils.data import Dataset

IGNORE = -100


class SFTDataset(Dataset):
    """Prompt + response (+ EOS). Loss is computed on response tokens only.

    v1 trained with labels == input_ids after padding to a fixed length, with
    pad == EOS. That scored the model on every padding position (trivially easy
    tokens), which inflated the loss improvement. Here the prompt and any padding
    are masked with -100, and sequences are padded per batch.
    """

    def __init__(self, rows: list[dict], tokenizer, max_len: int = 512):
        self.items: list[tuple[list[int], list[int]]] = []
        self.truncated = 0
        eos = tokenizer.eos_token_id
        for r in rows:
            p = tokenizer(r["prompt"], add_special_tokens=False)["input_ids"]
            a = tokenizer(r["response"], add_special_tokens=False)["input_ids"] + [eos]
            if len(p) + len(a) > max_len:
                self.truncated += 1
                a = a[: max(1, max_len - len(p))]
                p = p[: max_len - len(a)]
            ids = p + a
            labels = [IGNORE] * len(p) + a
            self.items.append((ids, labels))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        return self.items[i]


def make_collate(pad_id: int):
    def collate(batch):
        n = max(len(ids) for ids, _ in batch)
        input_ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), n), IGNORE, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for i, (ids, lab) in enumerate(batch):
            input_ids[i, : len(ids)] = torch.tensor(ids)
            labels[i, : len(lab)] = torch.tensor(lab)
            mask[i, : len(ids)] = 1
        return {"input_ids": input_ids, "attention_mask": mask, "labels": labels}

    return collate


@torch.no_grad()
def response_nll(model, loader, device) -> tuple[float, int]:
    """Summed negative log-likelihood and token count over response tokens."""
    model.eval()
    total, count = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        shift_logits = logits[:, :-1].reshape(-1, logits.size(-1))
        shift_labels = batch["labels"][:, 1:].reshape(-1)
        total += torch.nn.functional.cross_entropy(
            shift_logits.float(), shift_labels, ignore_index=IGNORE, reduction="sum"
        ).item()
        count += int((shift_labels != IGNORE).sum())
    return total, count


def perplexity(model, loader, device) -> float:
    nll, n = response_nll(model, loader, device)
    return math.exp(nll / n) if n else float("nan")
