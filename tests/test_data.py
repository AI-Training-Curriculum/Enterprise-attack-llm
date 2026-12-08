import json

from attack_llm import data


def test_clean_text_strips_citations_links_and_tags():
    t = data.clean_text("Use (Citation: Foo) [PowerShell](https://x.y) and <code>cmd</code>.")
    assert t == "Use PowerShell and cmd."


def test_load_techniques_filters_revoked_deprecated_and_empty(bundle):
    techs = data.load_techniques(bundle)
    assert set(techs) == {"T1059", "T1059.003", "T1566"}


def test_relationships_and_tactics(bundle):
    techs = data.load_techniques(bundle)
    assert techs["T1566"].mitigations == [("M1049", "Antivirus/Antimalware")]  # deprecated M1000 excluded
    assert techs["T1059.003"].detections == [("DET0001", "Detect cmd abuse")]
    assert techs["T1059"].tactics == ["Execution", "Persistence"]
    assert "Citation" not in techs["T1059"].description


def test_make_samples_only_emit_tasks_with_data(bundle):
    techs = data.load_techniques(bundle)
    tasks = lambda tid: {s["task"] for s in data.make_samples(techs[tid])}  # noqa: E731
    assert tasks("T1566") == {"explain", "name", "tactic", "classify", "mitigations"}
    assert tasks("T1059.003") == {"explain", "name", "tactic", "classify", "detection"}
    for s in data.make_samples(techs["T1566"]):
        assert s["prompt"].endswith("\n") and s["response"]


def test_split_is_deterministic_and_keeps_families_together(bundle, tmp_path):
    fams = [f"T{n}" for n in range(1000, 1400)]
    a, b = data.split_families(fams, seed=1), data.split_families(fams, seed=1)
    assert a == b
    counts = {s: list(a.values()).count(s) for s in ("train", "val", "test")}
    assert 0.7 < counts["train"] / len(fams) < 0.9 and counts["val"] > 0 and counts["test"] > 0
    assert a != data.split_families(fams, seed=2)

    data.build_dataset(bundle, tmp_path, seed=1)
    seen = {}
    for split in ("train", "val", "test"):
        for line in (tmp_path / f"{split}.jsonl").read_text().splitlines():
            fam = json.loads(line)["technique_id"].split(".")[0]
            assert seen.setdefault(fam, split) == split, "a technique family leaked across splits"


def test_meta_lists_valid_ids(bundle, tmp_path):
    meta = data.build_dataset(bundle, tmp_path)
    assert {"T1059", "T1059.003", "M1049", "DET0001"} <= set(meta["valid_ids"])
    # IDs that exist in the release but are revoked/deprecated are real, not fabricated.
    assert {"T9999", "T8888", "M1000"} <= set(meta["valid_ids"])


def test_classify_snippet_keeps_short_descriptions_whole(bundle):
    techs = data.load_techniques(bundle)
    prompt = next(s["prompt"] for s in data.make_samples(techs["T1566"]) if s["task"] == "classify")
    assert "Adversaries may send phishing messages.\n" in prompt
    long = data.make_samples(techs["T1566"], max_classify_chars=22)  # "Adversaries may send p" -> drop partial word
    snippet = next(s["prompt"] for s in long if s["task"] == "classify").split("\n")[1]
    assert snippet == "Adversaries may send"
