"""Verify frozen inputs and study behavior without invoking any model service."""

import json
import pytest
from studies.common import Replay
from studies.reproduce import check_inputs
from src.core import ROOT
from src.llm_prompts import build_requests
from src.reader_benchmark import load_panel
from utilities.verification.validate import strict_validate


def test_frozen_inputs():
    check_inputs()
    for name, n in [("model", 165), ("budget", 18), ("feedback", 20)]:
        assert len(Replay(name, n).data) == n


def test_reconstructed_prompt_and_duplicate_rejection():
    panel = load_panel(ROOT / "artifacts/network_panel.json")
    seed = json.loads((ROOT / "config/readers.yaml").read_text())["shuffle_seed"]
    prompt = build_requests(panel, seed)[0]
    spec = dict(
        model="gpt-6.2-astra",
        case=0,
        stage="reader",
        repeat=0,
        max_tokens=4096,
        messages=prompt["messages"],
    )
    archive = Replay("model", 165)
    with pytest.raises(ValueError):
        archive.take(dict(spec, max_tokens=1))
    assert archive.take(spec)["raw"]
    with pytest.raises(ValueError):
        archive.take(spec)


def test_strict_tampering():
    r = json.loads((ROOT / "experiments/receipt.json").read_text())
    r["cases"][0]["new_policy_errors"] = 1
    with pytest.raises(ValueError):
        strict_validate(r)
