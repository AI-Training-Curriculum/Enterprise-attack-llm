"""Task-level scoring that does not need torch. Pure functions, unit-tested."""
from __future__ import annotations

import re

_ID = re.compile(r"\b(?:T\d{4}(?:\.\d{3})?|M\d{4}|DET\d{4})\b")
_MID = re.compile(r"\bM\d{4}\b")
_DET = re.compile(r"\bDET\d{4}\b")


def extract_ids(text: str) -> list[str]:
    return _ID.findall(text)


def fabricated_id_rate(text: str, valid_ids: set[str]) -> tuple[int, int]:
    """(# distinct ATT&CK-style IDs in `text` that do not exist, # distinct IDs in `text`).

    IDs are de-duplicated per generation, so a model stuck repeating one valid ID
    cannot dilute the fabrication rate.
    """
    ids = set(extract_ids(text))
    return sum(i not in valid_ids for i in ids), len(ids)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _first_line(s: str) -> str:
    return s.strip().split("\n", 1)[0]


def prf(pred: set[str], gold: set[str]) -> tuple[float, float, float]:
    """Precision, recall, F1 of two sets. Empty prediction -> (0, 0, 0)."""
    if not pred or not gold:
        return 0.0, 0.0, 0.0
    tp = len(pred & gold)
    p, r = tp / len(pred), tp / len(gold)
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def _tactic_set(s: str) -> set[str]:
    return {_norm(x) for x in _first_line(s).split(",") if x.strip()}


def score(task: str, generated: str, gold: str) -> dict[str, float]:
    """Score one generation against gold. Returns metric_name -> value in [0, 1]."""
    if task == "name":
        return {"exact_match": float(_norm(_first_line(generated)) == _norm(gold))}
    if task in ("tactic", "classify"):
        _, _, f1 = prf(_tactic_set(generated), _tactic_set(gold))
        return {"set_f1": f1, "exact_match": float(_tactic_set(generated) == _tactic_set(gold))}
    if task == "mitigations":
        _, r, f1 = prf(set(_MID.findall(generated)), set(_MID.findall(gold)))
        return {"id_f1": f1, "id_recall": r}
    if task == "detection":
        _, r, f1 = prf(set(_DET.findall(generated)), set(_DET.findall(gold)))
        return {"id_f1": f1, "id_recall": r}
    return {}  # "explain": free text, scored by perplexity and fabricated-ID rate only


def aggregate(rows: list[dict]) -> dict:
    """rows: {'task', 'scores': {...}, 'fab': int, 'ids': int}. -> per-task means + overall fabrication rate."""
    by_task: dict[str, dict[str, list[float]]] = {}
    fab = ids = 0
    for r in rows:
        fab += r["fab"]
        ids += r["ids"]
        for k, v in r["scores"].items():
            by_task.setdefault(r["task"], {}).setdefault(k, []).append(v)
    out = {
        task: {k: sum(v) / len(v) for k, v in ms.items()} | {"n": len(ms[next(iter(ms))])}
        for task, ms in by_task.items()
    }
    out["_fabricated_id_rate"] = (fab / ids) if ids else None
    out["_ids_emitted"] = ids
    return out
