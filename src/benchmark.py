"""Replayed scripted controls; not claimed to be genuine WSP model answers."""

import json, time, resource, platform
from pathlib import Path
import numpy as np
from .core import (
    ROOT,
    load_weights,
    run_case,
    digest,
    edit_candidate,
    serial,
    weight_hash,
)


def claim(cell):
    return {
        "verdict": "deviates",
        "diagnosis": {"type": "cell_avoidance", "target_cell": cell},
    }


def patch(w, k, i, new):
    return {"tensor": k, "index": [i], "old": float(w[k][i]), "new": float(new)}


def cases():
    base = load_weights()
    faulty = {k: v.copy() for k, v in base.items()}
    # The original network is clean on unique-optimal cell 1 positions, but NOT globally healthy.
    faulty["2.bias"][1] -= 0.413
    fix = patch(faulty, "2.bias", 1, base["2.bias"][1])
    bad = patch(faulty, "2.bias", 3, -100.0)
    collateral = patch(faulty, "2.bias", 3, -100.0)
    stale = {**fix, "old": fix["old"] + 1}
    return [
        ("correct_diagnosis_repair", faulty, claim(1), [fix], "accept_repair", True),
        ("wrong_cell", faulty, claim(3), [fix], "defer", False),
        (
            "false_alarm_clean_scope",
            base,
            claim(1),
            [patch(base, "2.bias", 1, 0.0)],
            "defer",
            False,
        ),
        ("false_follows", faulty, {"verdict": "follows"}, None, "defer", False),
        ("missing_edit", faulty, claim(1), None, "defer", True),
        ("wrong_edit", faulty, claim(1), [bad], "defer", True),
        ("collateral_damage", faulty, claim(1), [fix, collateral], "defer", True),
        ("corrupted_patch", faulty, claim(1), [stale], "defer", True),
        (
            "unsupported_diagnosis",
            faulty,
            {"verdict": "deviates", "diagnosis": {"type": "unknown"}},
            [fix],
            "defer",
            None,
        ),
    ]


def run(config, device):
    if device != "cpu":
        raise ValueError("Only CPU is supported")
    start = time.perf_counter()
    spec = json.loads(Path(config).read_text())
    all_cases = cases()
    selected = (
        all_cases
        if spec["cases"] == "all"
        else [c for c in all_cases if c[0] in spec["cases"]]
    )
    if not selected:
        raise ValueError("No cases selected")
    records = []
    out = ROOT / "experiments"
    out.mkdir(exist_ok=True)
    accepted_dir = out / "accepted"
    accepted_dir.mkdir(exist_ok=True)
    for name, *_ in all_cases:
        (accepted_dir / f"{name}.json").unlink(missing_ok=True)
    for name, w, claim_, patch_, expected, truth in selected:
        r = run_case(w, claim_, patch_, spec["sparsity_budget"])
        r.update(case=name, expected_decision=expected, expected_diagnosis_truth=truth)
        records.append(r)
        if r["decision"] == "accept_repair":
            candidate, _ = edit_candidate(w, patch_, spec["sparsity_budget"])
            assert weight_hash(candidate) == r["committed_sha256"]
            (accepted_dir / f"{name}.json").write_text(
                json.dumps(serial(candidate), indent=2) + "\n"
            )
    expected_accept = sum(r["expected_decision"] == "accept_repair" for r in records)
    bad = [r for r in records if r["expected_decision"] != "accept_repair"]
    verified = sum(
        r["diagnosis_result"]["status"] in ("verified", "contradicted") for r in records
    )
    metrics = {
        "cases": len(records),
        "correct_decisions": sum(
            r["decision"] == r["expected_decision"] for r in records
        ),
        "false_admission_count": sum(r["decision"] == "accept_repair" for r in bad),
        "unacceptable_cases": len(bad),
        "unnecessary_deferral_count": sum(
            r["decision"] != "accept_repair"
            and r["expected_decision"] == "accept_repair"
            for r in records
        ),
        "acceptable_cases": expected_accept,
        "checker_coverage": verified / len(records),
        "injected_failure_detection_count": sum(r["decision"] == "defer" for r in bad),
        "repair_success_count": sum(
            r["decision"] == "accept_repair" and r["remaining_target_violations"] == 0
            for r in records
        ),
        "repair_attempts": sum(
            r["diagnosis_result"]["action"] == "authorize_edit" for r in records
        ),
    }
    trace = {
        "schema_version": "0.1-project",
        "mode": "scripted_cpu_replay",
        "config": spec,
        "cases": records,
        "policy_metrics": metrics,
    }
    out = ROOT / "experiments"
    out.mkdir(exist_ok=True)
    (out / "receipt.json").write_text(
        json.dumps(trace, indent=2, allow_nan=False) + "\n"
    )
    (out / "trace.json").write_text(
        json.dumps(
            {"trace_sha256": digest(trace), "case_names": [r["case"] for r in records]},
            indent=2,
        )
        + "\n"
    )
    compute = {
        "device": "cpu",
        "wall_seconds": time.perf_counter() - start,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "api_calls": 0,
        "api_cost_usd": 0,
        "gpu_hours": 0,
        "rss_platform": "Linux",
    }
    (out / "compute.json").write_text(json.dumps(compute, indent=2) + "\n")
    print(json.dumps({"metrics": metrics, "compute": compute}, indent=2))
    if metrics["correct_decisions"] != len(records):
        raise SystemExit("Unexpected gate decision")
