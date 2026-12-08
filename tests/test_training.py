"""Tests that need torch/transformers. Skipped automatically if they are not installed."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("tokenizers")

from attack_llm import data, smoke  # noqa: E402
from attack_llm.modeling import IGNORE, SFTDataset, make_collate  # noqa: E402


def _big_bundle(n=80):
    objs = [{"type": "x-mitre-tactic", "id": "x-mitre-tactic--1", "x_mitre_shortname": "execution",
             "name": "Execution"}]
    for i in range(n):
        objs.append({
            "type": "attack-pattern", "id": f"attack-pattern--{i}", "name": f"Technique {i}",
            "description": f"Adversaries may do thing number {i} to run code on a host.",
            "external_references": [{"source_name": "mitre-attack", "external_id": f"T{1000 + i}"}],
            "kill_chain_phases": [{"kill_chain_name": "mitre-attack", "phase_name": "execution"}],
        })
    return {"objects": objs}


@pytest.fixture
def tiny(tmp_path):
    data_dir = tmp_path / "data"
    data.build_dataset(_big_bundle(), data_dir, seed=0)
    model_dir = smoke.make_tiny(data_dir, tmp_path / "tiny", vocab_size=300)
    return data_dir, model_dir


def _tok(model_dir):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    tok.pad_token = tok.eos_token
    return tok


def test_prompt_and_padding_are_masked(tiny):
    data_dir, model_dir = tiny
    tok = _tok(model_dir)
    rows = [{"prompt": "Q?\n", "response": "A long answer here"}, {"prompt": "Q?\n", "response": "A"}]
    ds = SFTDataset(rows, tok, max_len=64)
    batch = make_collate(tok.pad_token_id)([ds[0], ds[1]])
    n_prompt = len(tok("Q?\n", add_special_tokens=False)["input_ids"])
    assert (batch["labels"][:, :n_prompt] == IGNORE).all()  # prompt never trains
    short = batch["labels"][1]
    assert (short[batch["attention_mask"][1] == 0] == IGNORE).all()  # padding never trains
    assert short[n_prompt:][short[n_prompt:] != IGNORE][-1] == tok.eos_token_id  # response ends with EOS


def test_truncation_keeps_a_response_token_and_is_counted(tiny):
    _, model_dir = tiny
    tok = _tok(model_dir)
    ds = SFTDataset([{"prompt": "Q?\n", "response": "word " * 200}], tok, max_len=16)
    ids, labels = ds[0]
    assert len(ids) <= 16 and any(label != IGNORE for label in labels) and ds.truncated == 1


def test_end_to_end_train_and_evaluate(tiny, tmp_path):
    from attack_llm import evaluate, train

    data_dir, model_dir = tiny
    out = tmp_path / "run"
    summary = train.main(["--data", str(data_dir), "--model", str(model_dir), "--out", str(out),
                          "--epochs", "1", "--batch-size", "4", "--max-len", "128"])
    assert (out / "best" / "config.json").exists() and summary["best_val_ppl"] > 0
    res = evaluate.main(["--model", str(out / "best"), "--base", str(model_dir), "--data", str(data_dir),
                         "--out", str(tmp_path / "res"), "--per-task", "1", "--max-len", "128"])
    assert "Constant-answer reference" in (tmp_path / "res" / "RESULTS.md").read_text()
    assert set(res["held-out techniques (test)"]) == {"fine-tuned", "base (untuned)"}


def test_training_refuses_an_empty_validation_split(tiny, tmp_path):
    from attack_llm import train

    data_dir, model_dir = tiny
    with pytest.raises(SystemExit, match="empty split"):
        train.main(["--data", str(_empty_val(data_dir, tmp_path)), "--model", str(model_dir),
                    "--out", str(tmp_path / "r"), "--epochs", "1"])


def _empty_val(data_dir, tmp_path):
    import shutil

    d = tmp_path / "noval"
    shutil.copytree(data_dir, d)
    (d / "val.jsonl").write_text("")
    return d
