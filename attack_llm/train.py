"""Fine-tune a causal LM on ATT&CK instruction data.

    python -m attack_llm.train --data data/processed --out outputs/run1 --epochs 5

Each epoch is scored on the validation split (perplexity over response tokens);
the best epoch is kept and training stops after `--patience` epochs without
improvement. Seeds, arguments and library versions are written next to the model.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

from .data import load_jsonl
from .modeling import SFTDataset, make_collate, perplexity


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=Path("outputs/run"))
    ap.add_argument("--model", default="distilgpt2", help="HF id or local path")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None, help="use only N rows per split (smoke tests)")
    args = ap.parse_args(argv)

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device)

    def rows(name: str) -> list[dict]:
        r = load_jsonl(args.data / f"{name}.jsonl")
        return r[: args.limit] if args.limit else r

    train_ds = SFTDataset(rows("train"), tokenizer, args.max_len)
    val_ds = SFTDataset(rows("val"), tokenizer, args.max_len)
    collate = make_collate(tokenizer.pad_token_id)
    g = torch.Generator().manual_seed(args.seed)
    train_dl = DataLoader(train_ds, args.batch_size, shuffle=True, collate_fn=collate, generator=g)
    val_dl = DataLoader(val_ds, args.batch_size, collate_fn=collate)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise SystemExit(f"empty split (train={len(train_ds)}, val={len(val_ds)}); rebuild the dataset "
                         "or raise --limit")
    print(f"train={len(train_ds)} val={len(val_ds)} truncated(train)={train_ds.truncated} device={device}")

    no_decay = ("bias", "ln_", "layer_norm")
    params = [
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
         "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)],
         "weight_decay": 0.0},
    ]
    optim = torch.optim.AdamW(params, lr=args.lr)
    total_steps = args.epochs * len(train_dl)
    sched = get_linear_schedule_with_warmup(optim, int(args.warmup_ratio * total_steps), total_steps)

    args.out.mkdir(parents=True, exist_ok=True)
    log = (args.out / "metrics.jsonl").open("w")
    best_ppl, best_epoch, bad = float("inf"), 0, 0
    base_ppl = perplexity(model, val_dl, device)  # epoch 0 = pre-trained model, before any tuning
    print(f"epoch 0 val_ppl={base_ppl:.2f} (untuned)")
    log.write(json.dumps({"epoch": 0, "val_ppl": base_ppl}) + "\n")
    log.flush()

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        run, n = 0.0, 0
        for batch in train_dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()
            optim.zero_grad(set_to_none=True)
            run += loss.item()
            n += 1
            if n % 50 == 0:
                print(f"  epoch {epoch} step {n}/{len(train_dl)} loss={run / n:.3f}", flush=True)
        val_ppl = perplexity(model, val_dl, device)
        rec = {"epoch": epoch, "train_loss": run / n, "val_ppl": val_ppl,
               "lr": sched.get_last_lr()[0], "elapsed_s": round(time.time() - t0)}
        print(rec)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if val_ppl < best_ppl:
            best_ppl, best_epoch, bad = val_ppl, epoch, 0
            model.save_pretrained(args.out / "best")
            tokenizer.save_pretrained(args.out / "best")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop: no val improvement for {args.patience} epochs")
                break
    log.close()

    summary = {
        "args": {k: str(v) for k, v in vars(args).items()},
        "best_epoch": best_epoch, "best_val_ppl": best_ppl, "untuned_val_ppl": base_ppl,
        "train_truncated": train_ds.truncated,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
    }
    (args.out / "train_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
