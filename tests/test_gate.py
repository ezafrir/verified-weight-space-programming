from src.benchmark import cases
from src.core import run_case, weight_hash
from utilities.verification.validate import validate
import pytest


@pytest.mark.parametrize(
    "name,w,claim,patch,expected,truth", cases(), ids=[c[0] for c in cases()]
)
def test_gate(name, w, claim, patch, expected, truth):
    old = weight_hash(w)
    r = run_case(w, claim, patch)
    assert r["decision"] == expected
    assert weight_hash(w) == old
    if expected == "accept_repair":
        assert r["remaining_target_violations"] == 0 and r["new_policy_errors"] == 0
        assert r["parameters_changed"] == 1
    else:
        assert r["committed_sha256"] == old
    validate({"schema_version": "0.1-project", "cases": [r]})


def test_deterministic():
    _, w, c, p, _, _ = cases()[0]
    assert run_case(w, c, p) == run_case(w, c, p)
