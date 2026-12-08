"""Build a tiny random GPT-2 + locally trained BPE tokenizer, for offline smoke tests.

Lets the whole pipeline (train -> evaluate) run in seconds on a laptop or in CI
without downloading anything. The resulting model is meaningless; it only proves
the code path works.  Usage:  python -m attack_llm.smoke --data data/processed --out /tmp/tiny
"""
from __future__ import annotations

import argparse
from pathlib import Path

from tokenizers import ByteLevelBPETokenizer
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from .data import load_jsonl


def make_tiny(data_dir: Path, out: Path, vocab_size: int = 600) -> Path:
    rows = load_jsonl(data_dir / "train.jsonl")
    texts = [r["prompt"] + r["response"] for r in rows]
    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator(texts, vocab_size=vocab_size, special_tokens=["<|endoftext|>"])
    tok = PreTrainedTokenizerFast(
        tokenizer_object=bpe._tokenizer, eos_token="<|endoftext|>", bos_token="<|endoftext|>"
    )
    cfg = GPT2Config(
        vocab_size=len(tok), n_positions=512, n_embd=64, n_layer=2, n_head=2,
        bos_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id,
    )
    out.mkdir(parents=True, exist_ok=True)
    GPT2LMHeadModel(cfg).save_pretrained(out)
    tok.save_pretrained(out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=Path("/tmp/tiny-gpt2"))
    a = ap.parse_args()
    print(make_tiny(a.data, a.out))
