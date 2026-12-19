"""Project-local receipt validation, NOT the instructor's cumulative-interface validator."""

import argparse, json
from pathlib import Path
from src.core import digest


def validate(data):
    if data.get("schema_version") != "0.1-project" or not data.get("cases"):
        raise ValueError("Invalid receipt envelope")
    for r in data["cases"]:
        if digest(r["claim"]) != r["provenance"]["claim_sha256"]:
            raise ValueError("Claim digest mismatch")
        if r["network_sha256"] != r["provenance"]["parameter_evidence_sha256"]:
            raise ValueError("Provenance mismatch")
        if set(r["obligations"]) != {
            "diagnosis",
            "parameter_diff",
            "target_correction",
            "preservation",
        }:
            raise ValueError("Missing obligations")
        if r["decision"] == "accept_repair":
            if (
                not all(v == "pass" for v in r["obligations"].values())
                or not r["candidate_sha256"]
                or r["committed_sha256"] != r["candidate_sha256"]
            ):
                raise ValueError("Unsafe admission")
        elif r["decision"] in ("defer", "retain_original"):
            if r["committed_sha256"] != r["network_sha256"]:
                raise ValueError("Unexpected commit")
            if (
                r["decision"] == "retain_original"
                and r["diagnosis_result"]["action"] != "retain_original"
            ):
                raise ValueError("Unverified retention")
        else:
            raise ValueError("Unknown action")
    return True


def strict_validate(data):
    """Recompute the selected scripted cases using their original inputs."""
    from src.benchmark import cases
    from src.core import run_case

    validate(data)
    config = data["config"]
    chosen = config["cases"]
    expected = [r for r in cases() if chosen == "all" or r[0] in chosen]
    if not expected or len(expected) != len(data["cases"]):
        raise ValueError("Wrong case count")
    for record, (name, w, claim, patch, decision, truth) in zip(
        data["cases"], expected
    ):
        actual = run_case(w, claim, patch, config["sparsity_budget"])
        actual.update(
            case=name, expected_decision=decision, expected_diagnosis_truth=truth
        )
        if digest(record) != digest(actual) or actual["decision"] != decision:
            raise ValueError("Receipt mismatch for " + name)
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--strict", action="store_true")
    p.add_argument("receipt", type=Path)
    args = p.parse_args()
    data = json.loads(args.receipt.read_text())
    if args.strict:
        strict_validate(data)
        trace = json.loads(args.receipt.with_name("trace.json").read_text())
        if trace["trace_sha256"] != digest(data) or trace["case_names"] != [
            r["case"] for r in data["cases"]
        ]:
            raise ValueError("Trace mismatch")
    else:
        validate(data)
    print("PASS: project receipt validation")
