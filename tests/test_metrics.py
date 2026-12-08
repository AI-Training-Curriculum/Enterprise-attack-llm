import pytest

from attack_llm import metrics as m


def test_fabricated_ids():
    valid = {"T1566", "M1049"}
    assert m.fabricated_id_rate("see T1566, M1049 and T0001 or M9999", valid) == (2, 4)
    assert m.fabricated_id_rate("no ids here", valid) == (0, 0)


def test_repeated_valid_ids_do_not_dilute_fabrication():
    assert m.fabricated_id_rate("M1049 " * 9 + "M9999", {"M1049"}) == (1, 2)


def test_prf_edge_cases():
    assert m.prf(set(), {"a"}) == (0.0, 0.0, 0.0)
    assert m.prf({"a", "b"}, {"a", "c"}) == pytest.approx((0.5, 0.5, 0.5))


def test_score_name_is_case_and_space_insensitive_first_line_only():
    assert m.score("name", "  phishing \nblah", "Phishing") == {"exact_match": 1.0}
    assert m.score("name", "Spearphishing", "Phishing") == {"exact_match": 0.0}


def test_score_tactics_set_semantics():
    s = m.score("tactic", "Persistence, Execution", "Execution, Persistence")
    assert s == {"set_f1": 1.0, "exact_match": 1.0}
    assert m.score("classify", "Execution", "Execution, Persistence")["exact_match"] == 0.0


def test_score_mitigations_uses_ids_not_names():
    gold = "M1049: Antivirus/Antimalware\nM1017: User Training"
    s = m.score("mitigations", "M1049: something else\nM1031: x", gold)
    assert s["id_recall"] == 0.5 and s["id_f1"] == pytest.approx(0.5)


def test_aggregate():
    rows = [
        {"task": "name", "scores": {"exact_match": 1.0}, "fab": 0, "ids": 0},
        {"task": "name", "scores": {"exact_match": 0.0}, "fab": 1, "ids": 2},
    ]
    agg = m.aggregate(rows)
    assert agg["name"] == {"exact_match": 0.5, "n": 2}
    assert agg["_fabricated_id_rate"] == 0.5
