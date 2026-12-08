"""Evaluate the fine-tuned model against the untuned base model on held-out techniques.

    python -m attack_llm.evaluate --model outputs/run1/best --base distilgpt2 --data data/processed

Reports, per model:
  * perplexity over response tokens on the held-out split (and on a sample of
    *training* techniques, so memorisation and generalisation are visible separately)
  * greedy-decoded accuracy for name / tactic / classify / mitigations / detection
  * the rate of fabricated ATT&CK IDs (IDs that do not exist in the pinned release)
Writes results/results.json and results/RESULTS.md.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import metrics
from .data import TASKS, load_jsonl
from .modeling import SFTDataset, make_collate, perplexity

MAX_NEW = {"name": 24, "tactic": 32, "classify": 32, "mitigations": 160, "detection": 160, "explain": 200}


@torch.no_grad()
def generate(model, tok, prompt: str, max_new: int, device) -> str:
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    out = model.generate(
        **enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
    )
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def evaluate_model(path: str, rows: list[dict], valid_ids: set[str], max_len: int, device, bs: int):
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(path).to(device).eval()

    ds = SFTDataset(rows, tok, max_len)
    ppl = perplexity(model, DataLoader(ds, bs, collate_fn=make_collate(tok.pad_token_id)), device)

    scored, examples = [], []
    for r in rows:
        gen = generate(model, tok, r["prompt"], MAX_NEW[r["task"]], device)
        fab, n_ids = metrics.fabricated_id_rate(gen, valid_ids)
        scored.append({"task": r["task"], "scores": metrics.score(r["task"], gen, r["response"]),
                       "fab": fab, "ids": n_ids})
        if len(examples) < 6 and r["task"] in ("mitigations", "tactic", "explain"):
            examples.append({"prompt": r["prompt"], "gold": r["response"][:300], "generated": gen[:300]})
    return {"perplexity": ppl, "metrics": metrics.aggregate(scored), "examples": examples}


def reference_baselines(rows: list[dict], train_rows: list[dict]) -> dict:
    """Score constant answers on the tactic tasks, so model numbers have a floor to beat.

    Tactic set-F1 can be gamed: listing every tactic earns partial credit on every
    question without reading it. These rows show what such shortcuts score.
    """
    counts = Counter(x.strip() for r in train_rows if r["task"] == "tactic" for x in r["response"].split(","))
    if not counts:
        return {}
    top = counts.most_common(1)[0][0]
    guesses = {f"always '{top}' (most common in train)": top, "always every tactic": ", ".join(sorted(counts))}
    out = {}
    for label, guess in guesses.items():
        scored = [{"task": r["task"], "scores": metrics.score(r["task"], guess, r["response"]), "fab": 0, "ids": 0}
                  for r in rows if r["task"] in ("tactic", "classify")]
        agg = metrics.aggregate(scored)
        out[label] = {t: v for t, v in agg.items() if not t.startswith("_")}
    return out


def subset(rows: list[dict], per_task: int | None, seed: int) -> list[dict]:
    if not per_task:
        return rows
    rng = random.Random(seed)
    out = []
    for task in TASKS:
        pool = [r for r in rows if r["task"] == task]
        rng.shuffle(pool)
        out += pool[:per_task]
    return out


def render_markdown(res: dict, meta: dict, baselines: dict | None = None) -> str:
    lines = [
        "# Evaluation results", "",
        f"ATT&CK release: `{meta['attack_release']}`. Greedy decoding. "
        f"Held-out split = {meta['techniques_per_split']['test']} techniques from technique families "
        "that never appear in training or validation. Perplexity is over response tokens only. "
        "Fabricated-ID rate counts distinct IDs per answer. Held-out `detection` recall is 0 by "
        "construction: each detection strategy belongs to one technique, so no held-out DET ID is "
        "ever seen in training.", "",
    ]
    for split, by_model in res.items():
        lines += [f"## {split}", "", "| Model | Perplexity | Fabricated-ID rate |", "|---|---|---|"]
        for name, r in by_model.items():
            f = r["metrics"]["_fabricated_id_rate"]
            lines.append(f"| {name} | {r['perplexity']:.2f} | {'n/a' if f is None else f'{f:.1%}'} "
                         f"({r['metrics']['_ids_emitted']} IDs emitted) |")
        lines += ["", "| Task | Metric | " + " | ".join(by_model) + " |", "|---|---|" + "---|" * len(by_model)]
        tasks = sorted({t for r in by_model.values() for t in r["metrics"] if not t.startswith("_")})
        for t in tasks:
            keys = sorted({k for r in by_model.values() for k in r["metrics"].get(t, {}) if k != "n"})
            for k in keys:
                vals = [f"{r['metrics'].get(t, {}).get(k, float('nan')):.3f}" for r in by_model.values()]
                n = next(iter(by_model.values()))["metrics"].get(t, {}).get("n", "?")
                lines.append(f"| {t} (n={n}) | {k} | " + " | ".join(vals) + " |")
        lines.append("")
        if baselines and baselines.get(split):
            lines += ["Constant-answer reference (no model; a model should beat these):", "",
                      "| Constant answer | Task | set_f1 | exact_match |", "|---|---|---|---|"]
            for label, by_task in baselines[split].items():
                for t, ms in sorted(by_task.items()):
                    lines.append(f"| {label} | {t} | {ms['set_f1']:.3f} | {ms['exact_match']:.3f} |")
            lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="fine-tuned model dir")
    ap.add_argument("--base", default="distilgpt2", help="untuned base model for comparison")
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--per-task", type=int, default=None, help="cap examples per task (speed)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = json.loads((args.data / "meta.json").read_text())
    valid = set(meta["valid_ids"])
    train_rows = load_jsonl(args.data / "train.jsonl")
    splits = {
        "held-out techniques (test)": subset(load_jsonl(args.data / "test.jsonl"), args.per_task, args.seed),
        "seen techniques (train sample)": subset(train_rows, args.per_task or 40, args.seed),
    }
    results = {}
    for split, rows in splits.items():
        results[split] = {
            "fine-tuned": evaluate_model(args.model, rows, valid, args.max_len, device, args.batch_size),
            "base (untuned)": evaluate_model(args.base, rows, valid, args.max_len, device, args.batch_size),
        }
    baselines = {split: reference_baselines(rows, train_rows) for split, rows in splits.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(
        json.dumps(results | {"_reference_baselines": baselines}, indent=2))
    md = render_markdown(results, meta, baselines)
    (args.out / "RESULTS.md").write_text(md)
    print(md)
    return results


if __name__ == "__main__":
    main()
