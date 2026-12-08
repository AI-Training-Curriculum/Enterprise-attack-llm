"""Build instruction-style training data from the MITRE ATT&CK Enterprise STIX bundle.

Differences from the v1 notebooks (see legacy/):
  * ATT&CK is pinned to a release tag, so the dataset is reproducible.
  * Samples are built for six tasks, including mitigations and detections taken
    from STIX *relationship* objects (v1 only used technique descriptions, yet
    was evaluated on mitigation and data-source prompts it never saw).
  * Train/val/test are split by technique *family* (a technique and its
    sub-techniques stay together), so held-out evaluation is not leaked.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

ATTACK_TAG = "ATT&CK-v20.1"
STIX_URL = (
    "https://raw.githubusercontent.com/mitre/cti/"
    + ATTACK_TAG.replace("&", "%26")
    + "/enterprise-attack/enterprise-attack.json"
)

TASKS = ("explain", "name", "tactic", "mitigations", "detection", "classify")

_CITATION = re.compile(r"\s*\(Citation:[^)]*\)")
_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
_SPACES = re.compile(r"[ \t]+")


def clean_text(text: str) -> str:
    """Strip citations, markdown links and HTML tags from ATT&CK prose."""
    text = _CITATION.sub("", text)
    text = _MD_LINK.sub(r"\1", text)
    text = _HTML_TAG.sub("", text)
    text = _SPACES.sub(" ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


@dataclass
class Technique:
    id: str
    name: str
    description: str
    tactics: list[str] = field(default_factory=list)
    mitigations: list[tuple[str, str]] = field(default_factory=list)  # (M-id, name)
    detections: list[tuple[str, str]] = field(default_factory=list)  # (DET-id, name)

    @property
    def family(self) -> str:
        """Parent technique id: T1059.003 -> T1059."""
        return self.id.split(".")[0]


def download_stix(dest: Path, url: str = STIX_URL) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        with urllib.request.urlopen(url, timeout=120) as r:  # noqa: S310 (fixed https URL)
            dest.write_bytes(r.read())
    return dest


def _ext_id(obj: dict) -> str | None:
    for ref in obj.get("external_references", []):
        if ref.get("source_name") == "mitre-attack" and ref.get("external_id"):
            return ref["external_id"]
    return None


def _active(obj: dict) -> bool:
    return not obj.get("revoked", False) and not obj.get("x_mitre_deprecated", False)


def load_techniques(bundle: dict) -> dict[str, Technique]:
    """Parse a STIX bundle into {technique_id: Technique} (active techniques only)."""
    objs = bundle["objects"]
    by_ref = {o["id"]: o for o in objs}
    tactic_names = {
        o["x_mitre_shortname"]: o["name"] for o in objs if o["type"] == "x-mitre-tactic"
    }

    techniques: dict[str, Technique] = {}
    ref_to_tid: dict[str, str] = {}
    for o in objs:
        if o["type"] != "attack-pattern" or not _active(o) or not o.get("description"):
            continue
        tid = _ext_id(o)
        if not tid:
            continue
        phases = [
            tactic_names.get(p["phase_name"], p["phase_name"])
            for p in o.get("kill_chain_phases", [])
            if p.get("kill_chain_name") == "mitre-attack"
        ]
        techniques[tid] = Technique(
            id=tid, name=o["name"], description=clean_text(o["description"]), tactics=sorted(phases)
        )
        ref_to_tid[o["id"]] = tid

    for o in objs:
        if o["type"] != "relationship" or o["target_ref"] not in ref_to_tid:
            continue
        src = by_ref.get(o["source_ref"])
        if src is None or not _active(src) or not _active(o):
            continue
        tech = techniques[ref_to_tid[o["target_ref"]]]
        sid = _ext_id(src)
        if o["relationship_type"] == "mitigates" and src["type"] == "course-of-action":
            if sid and sid.startswith("M"):
                tech.mitigations.append((sid, src["name"]))
        elif o["relationship_type"] == "detects" and src["type"] == "x-mitre-detection-strategy":
            if sid and sid.startswith("DET"):
                tech.detections.append((sid, src["name"]))

    for t in techniques.values():
        t.mitigations = sorted(set(t.mitigations))
        t.detections = sorted(set(t.detections))
    return techniques


def all_attack_ids(bundle: dict) -> set[str]:
    """Every ATT&CK external ID in the bundle, including revoked/deprecated objects.

    Used to decide whether a generated ID is *fabricated* (does not exist in the
    release). A real but deprecated ID is wrong, not fabricated.
    """
    return {i for o in bundle["objects"] if (i := _ext_id(o))}


def _fmt_pairs(pairs: list[tuple[str, str]]) -> str:
    return "\n".join(f"{i}: {n}" for i, n in pairs)


def make_samples(t: Technique, max_classify_chars: int = 600) -> list[dict]:
    """All (prompt, response) pairs for one technique. Prompts end in a newline."""
    label = f"{t.id} ({t.name})"
    out = [
        ("explain", f"Explain MITRE ATT&CK technique {label}:\n", t.description),
        ("name", f"What is the name of MITRE ATT&CK technique {t.id}?\n", t.name),
    ]
    if t.tactics:
        out.append(
            ("tactic", f"Which tactics does MITRE ATT&CK technique {label} belong to?\n",
             ", ".join(t.tactics))
        )
        # Generalisation task: the answer is inferable from the text in the prompt.
        snippet = t.description
        if len(snippet) > max_classify_chars:  # cut at a word boundary, only when truncating
            snippet = snippet[:max_classify_chars].rsplit(" ", 1)[0]
        out.append(
            ("classify",
             f"MITRE ATT&CK technique description:\n{snippet}\n"
             "Which tactics does this technique belong to?\n",
             ", ".join(t.tactics))
        )
    if t.mitigations:
        out.append(("mitigations", f"Which mitigations apply to {label}?\n", _fmt_pairs(t.mitigations)))
    if t.detections:
        out.append(
            ("detection", f"Which detection strategies cover {label}?\n", _fmt_pairs(t.detections))
        )
    return [
        {"technique_id": t.id, "task": task, "prompt": p, "response": r}
        for task, p, r in out
    ]


def split_families(
    families: list[str], seed: int = 42, fractions: tuple[float, float, float] = (0.8, 0.1, 0.1)
) -> dict[str, str]:
    """Deterministically assign each technique family to train/val/test.

    Uses a hash of (seed, family) so the assignment does not change when ATT&CK
    gains or loses unrelated techniques.
    """
    assert abs(sum(fractions) - 1.0) < 1e-9
    assignment = {}
    for fam in families:
        h = int(hashlib.sha256(f"{seed}:{fam}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        assignment[fam] = (
            "train" if h < fractions[0] else "val" if h < fractions[0] + fractions[1] else "test"
        )
    return assignment


def build_dataset(bundle: dict, out_dir: Path, seed: int = 42) -> dict:
    techniques = load_techniques(bundle)
    assignment = split_families(sorted({t.family for t in techniques.values()}), seed)
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for tid in sorted(techniques):
        t = techniques[tid]
        splits[assignment[t.family]].extend(make_samples(t))

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        with (out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    meta = {
        "attack_release": ATTACK_TAG,
        "seed": seed,
        "techniques": len(techniques),
        "samples": {k: len(v) for k, v in splits.items()},
        "techniques_per_split": {
            k: len({r["technique_id"] for r in v}) for k, v in splits.items()
        },
        "samples_per_task": {
            task: sum(r["task"] == task for rows in splits.values() for r in rows) for task in TASKS
        },
        # Every identifier that exists in the release: used to detect fabricated IDs in generations.
        "valid_ids": sorted(all_attack_ids(bundle)),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stix", type=Path, default=Path("data/raw/enterprise-attack.json"))
    ap.add_argument("--out", type=Path, default=Path("data/processed"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    bundle = json.loads(download_stix(args.stix).read_text(encoding="utf-8"))
    meta = build_dataset(bundle, args.out, args.seed)
    print(json.dumps({k: v for k, v in meta.items() if k != "valid_ids"}, indent=2))


if __name__ == "__main__":
    main()
