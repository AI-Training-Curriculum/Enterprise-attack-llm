"""A tiny synthetic STIX bundle so tests run offline and fast."""
import pytest


def _tech(i, tid, name, desc, phases=("execution",), **extra):
    return {
        "type": "attack-pattern", "id": f"attack-pattern--{i}", "name": name, "description": desc,
        "external_references": [{"source_name": "mitre-attack", "external_id": tid}],
        "kill_chain_phases": [{"kill_chain_name": "mitre-attack", "phase_name": p} for p in phases],
        **extra,
    }


@pytest.fixture
def bundle():
    objs = [
        {"type": "x-mitre-tactic", "x_mitre_shortname": "execution", "name": "Execution", "id": "x-mitre-tactic--1"},
        {"type": "x-mitre-tactic", "x_mitre_shortname": "persistence", "name": "Persistence", "id": "x-mitre-tactic--2"},
        _tech("a", "T1059", "Command and Scripting Interpreter",
              "Adversaries may abuse interpreters (Citation: Foo). See [PowerShell](https://x.y) and <code>cmd</code>.",
              ("execution", "persistence")),
        _tech("b", "T1059.003", "Windows Command Shell", "Adversaries may use cmd.exe.", ("execution",)),
        _tech("c", "T1566", "Phishing", "Adversaries may send phishing messages.", ("execution",)),
        _tech("d", "T9999", "Revoked one", "gone", revoked=True),
        _tech("e", "T8888", "Deprecated one", "old", x_mitre_deprecated=True),
        _tech("f", "T7777", "No description", ""),
        {"type": "course-of-action", "id": "course-of-action--1", "name": "Antivirus/Antimalware",
         "external_references": [{"source_name": "mitre-attack", "external_id": "M1049"}]},
        {"type": "course-of-action", "id": "course-of-action--2", "name": "Old mitigation", "x_mitre_deprecated": True,
         "external_references": [{"source_name": "mitre-attack", "external_id": "M1000"}]},
        {"type": "x-mitre-detection-strategy", "id": "x-mitre-detection-strategy--1", "name": "Detect cmd abuse",
         "external_references": [{"source_name": "mitre-attack", "external_id": "DET0001"}]},
        {"type": "relationship", "id": "relationship--1", "relationship_type": "mitigates",
         "source_ref": "course-of-action--1", "target_ref": "attack-pattern--c"},
        {"type": "relationship", "id": "relationship--2", "relationship_type": "mitigates",
         "source_ref": "course-of-action--2", "target_ref": "attack-pattern--c"},
        {"type": "relationship", "id": "relationship--3", "relationship_type": "detects",
         "source_ref": "x-mitre-detection-strategy--1", "target_ref": "attack-pattern--b"},
    ]
    return {"objects": objs}
