"""Ask the fine-tuned model one question:  python -m attack_llm.demo --model outputs/run1/best T1566"""
from __future__ import annotations

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .evaluate import MAX_NEW, generate

PROMPTS = {
    "explain": "Explain MITRE ATT&CK technique {t}:\n",
    "name": "What is the name of MITRE ATT&CK technique {t}?\n",
    "mitigations": "Which mitigations apply to {t}?\n",
    "detection": "Which detection strategies cover {t}?\n",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("technique", help="e.g. T1566 or T1059.003")
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", choices=PROMPTS, default="explain")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model).eval()
    print("NOTE: small generative model - output can contain fabricated details. "
          "Verify against attack.mitre.org.\n")
    print(generate(model, tok, PROMPTS[a.task].format(t=a.technique), MAX_NEW[a.task], torch.device("cpu")))


if __name__ == "__main__":
    main()
