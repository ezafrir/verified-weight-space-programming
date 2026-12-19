import copy
import json
import pytest
from src.core import ROOT, arrays, policy, audit, predict_states, digest
from src.readers import blackbox_reader, statistical_reader, calibrate_statistics
from src.reader_benchmark import load_panel, validate
from src.llm_prompts import build_requests
from verified_wsp.checker import check


@pytest.fixture(scope="module")
def panel():
    return load_panel(ROOT / "artifacts/network_panel.json")


def test_panel_healthy_faults_and_seeds(panel):
    entries = panel["networks"]
    assert len(entries) == 23
    assert len([n for n in entries if n["split"] == "calibration"]) == 2
    assert {n["parent_seed"] for n in entries if n["split"] == "evaluation"} == {
        11,
        22,
        33,
    }
    for n in entries:
        p = policy(arrays(n["weights"]))
        assert audit(p) == n["audit"]
        if n["planted_claim"] is None:
            assert (
                check(p.__getitem__, {"verdict": "follows"}).action == "retain_original"
            )
        else:
            assert check(p.__getitem__, n["planted_claim"]).action == "authorize_edit"


def test_subtle_faults(panel):
    subtle = [n for n in panel["networks"] if n["mechanism"].get("severity") == "low"]
    assert len(subtle) == 3
    assert all(0 < n["audit"]["policy_errors"] <= 10 for n in subtle)


def test_stats_uses_no_network_queries(panel):
    controls = [
        arrays(n["weights"]) for n in panel["networks"] if n["split"] == "calibration"
    ]
    cal = calibrate_statistics(controls)
    for w in controls:
        claim, evidence = statistical_reader(w, cal)
        assert claim == {"verdict": "follows"}
        assert evidence["queries"] == 0


def test_blackbox_query_budget_and_determinism(panel):
    w = arrays(panel["networks"][0]["weights"])
    queries = []

    def query(states):
        queries.append(len(states))
        return predict_states(w, states)

    a = blackbox_reader(query, 16, 42)
    b = blackbox_reader(query, 16, 42)
    assert a == b and queries == [16, 16]
    assert a[0] == {"verdict": "follows"}


def test_blackbox_invalid_responses():
    with pytest.raises(ValueError):
        blackbox_reader(lambda states: {s: 99 for s in states}, 16, 42)


def test_blind_requests(panel):
    requests = build_requests(panel, 1729)
    assert len(requests) == 21
    assert requests == build_requests(panel, 1729)
    assert all(
        set(r) == {"blind_id", "condition", "messages", "prompt_sha256"}
        for r in requests
    )
    assert all(r["prompt_sha256"] == digest(r["messages"]) for r in requests)
    control = build_requests(panel, 1729, False)
    assert [r["blind_id"] for r in requests] == [r["blind_id"] for r in control]
    assert len({r["prompt_sha256"] for r in control}) == 1
    assert all(
        "healthy_" not in str(r) and "planted_claim" not in str(r) for r in requests
    )


def test_cached_receipt_rejects_tampering(panel):
    # Cached evaluation results are shipped; test rejection before running evaluator.
    path = ROOT / "experiments/reader_receipt.json"
    receipt = json.loads(path.read_text())
    tampered = copy.deepcopy(receipt)
    tampered["cases"][0]["claim"] = {"verdict": "uncertain"}
    with pytest.raises(ValueError):
        validate(tampered, panel)
