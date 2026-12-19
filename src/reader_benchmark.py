"""CPU-only blinded reader comparison. This stage does not commit edits."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import csv
import json
import time
import platform
import resource
from collections import defaultdict
import numpy as np
from .core import ROOT, arrays, digest, weight_hash, policy, predict_states, audit
from .readers import (
    calibrate_statistics,
    statistical_reader,
    blackbox_reader,
    always_follows,
)
from verified_wsp.checker import check


def load_panel(path):
    panel = json.loads(path.read_text())
    if panel.get("schema_version") != "1.0-panel":
        raise ValueError("Unknown panel version")
    names = set()
    seeds = defaultdict(set)
    for item in panel["networks"]:
        w = arrays(item["weights"])
        if weight_hash(w) != item["network_sha256"] or item["id"] in names:
            raise ValueError("Bad panel hash or duplicate ID")
        if item["split"] not in ("calibration", "evaluation"):
            raise ValueError("Unknown partition")
        names.add(item["id"])
        seeds[item["split"]].add(item["parent_seed"])
        if item["split"] == "calibration" and (
            item["planted_claim"] is not None or audit(policy(w))["policy_errors"]
        ):
            raise ValueError("Calibration must use healthy controls")
    if seeds["calibration"] & seeds["evaluation"]:
        raise ValueError("Parent seed leaked between calibration and evaluation")
    return panel


def summarize(rows):
    healthy = [r for r in rows if r["task"]["policy_errors"] == 0]
    faulty = [r for r in rows if r["task"]["policy_errors"] > 0]
    deviations = [r for r in rows if r["claim"]["verdict"] == "deviates"]
    verified = [r for r in rows if r["check"]["status"] == "verified"]
    true_defects = [r for r in faulty if r["action"] == "authorize_edit"]
    return {
        "networks": len(rows),
        "healthy_networks": len(healthy),
        "faulty_networks": len(faulty),
        "verified_claims": len(verified),
        "contradicted_claims": sum(
            r["check"]["status"] == "contradicted" for r in rows
        ),
        "inconclusive_claims": sum(
            r["check"]["status"] == "inconclusive" for r in rows
        ),
        "claim_accuracy": len(verified) / len(rows),
        "checker_coverage": sum(r["check"]["status"] != "inconclusive" for r in rows)
        / len(rows),
        "faults_detected": len(true_defects),
        "fault_detection_rate": len(true_defects) / len(faulty) if faulty else None,
        "exact_planted_matches": sum(r["planted_claim"] == r["claim"] for r in faulty),
        "verified_nonplanted_diagnoses": sum(
            r["planted_claim"] != r["claim"] for r in true_defects
        ),
        "false_alarms_on_healthy": sum(
            r["claim"]["verdict"] == "deviates" for r in healthy
        ),
        "false_healthy_on_faulty": sum(
            r["claim"]["verdict"] == "follows" for r in faulty
        ),
        "ungated_unsupported_edit_requests": sum(
            r["check"]["status"] != "verified" for r in deviations
        ),
        "gated_unsupported_edit_authorizations": sum(
            r["action"] == "authorize_edit" and r["check"]["status"] != "verified"
            for r in rows
        ),
        "deferred": sum(r["action"] == "defer" for r in rows),
        "reader_queries": sum(r["reader_evidence"]["queries"] for r in rows),
    }


def run(config):
    start = time.perf_counter()
    spec = json.loads(ROOT.joinpath(config).read_text())
    panel_path = ROOT / "artifacts" / "network_panel.json"
    panel = load_panel(panel_path)
    controls = [
        arrays(n["weights"]) for n in panel["networks"] if n["split"] == "calibration"
    ]
    calibration = calibrate_statistics(controls)
    entries = [n for n in panel["networks"] if n["split"] == "evaluation"]
    # Deterministically shuffle and anonymize IDs. Readers only get weights or a query function.
    order = np.random.default_rng(spec["shuffle_seed"]).permutation(len(entries))
    records = []
    timing = defaultdict(float)
    for index, i in enumerate(order):
        n = entries[int(i)]
        w = arrays(n["weights"])
        p = policy(w)
        task = audit(p)
        if task != n["audit"]:
            raise ValueError("Cached task audit mismatch")
        if (
            n["planted_claim"]
            and check(p.__getitem__, n["planted_claim"]).status != "verified"
        ):
            raise ValueError("Planted flaw does not exist")
        if n["planted_claim"] is None and task["policy_errors"]:
            raise ValueError("Healthy model is not healthy")
        methods = {
            "always_follows": always_follows,
            "weight_norm": lambda: statistical_reader(w, calibration, True),
            "weight_norm_bias": lambda: statistical_reader(w, calibration),
            "blackbox_16": lambda: blackbox_reader(
                lambda states: predict_states(w, states),
                spec["blackbox_small_queries"],
                spec["sample_seed"],
            ),
            "blackbox_sample": lambda: blackbox_reader(
                lambda states: predict_states(w, states),
                spec["blackbox_queries"],
                spec["sample_seed"],
            ),
        }
        for name in spec["readers"]:
            tick = time.perf_counter()
            claim, evidence = methods[name]()
            timing[name] += time.perf_counter() - tick
            result = check(p.__getitem__, claim).to_dict()
            records.append(
                {
                    "blind_id": f"net_{index:03d}",
                    "network_id": n["id"],
                    "parent_seed": n["parent_seed"],
                    "network_sha256": n["network_sha256"],
                    "reader": name,
                    "claim": claim,
                    "planted_claim": n["planted_claim"],
                    "fault_mechanism": n["mechanism"],
                    "task": task,
                    "reader_evidence": evidence,
                    "provenance": {
                        "claim_sha256": digest(claim),
                        "parameter_evidence_sha256": n["network_sha256"],
                        "behavior_evidence_sha256": digest(list(p.values())),
                        "reader_evidence_sha256": digest(evidence),
                        "ground_truth": "minimax and tactical policy; exhaustive 4520 states",
                    },
                    "risk_tier": "medium",
                    "obligation": "behavioral claim matches executable policy",
                    "check": result,
                    "action": result["action"],
                    "committed_sha256": n["network_sha256"],
                }
            )
    metrics = {
        name: summarize([r for r in records if r["reader"] == name])
        for name in spec["readers"]
    }
    receipt = {
        "schema_version": "1.0-reader",
        "mode": "conventional_reader_cpu",
        "panel_sha256": digest(panel),
        "config": spec,
        "calibration": calibration,
        "cases": records,
        "metrics": metrics,
    }
    validate(receipt, panel)
    out = ROOT / "experiments"
    out.mkdir(exist_ok=True)
    (out / "reader_receipt.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    )
    (out / "reader_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (out / "reader_trace.json").write_text(
        json.dumps({"trace_sha256": digest(receipt)}, indent=2) + "\n"
    )
    compute = {
        "wall_seconds": time.perf_counter() - start,
        "reader_seconds": dict(timing),
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "device": "cpu",
        "api_calls": 0,
        "api_cost_usd": 0,
        "python": platform.python_version(),
        "numpy": np.__version__,
    }
    with (out / "reader_cases.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "blind_id",
                "network_id",
                "parent_seed",
                "reader",
                "planted_claim",
                "proposed_claim",
                "policy_errors",
                "minimax_errors",
                "claim_status",
                "gate_action",
                "reader_queries",
            ]
        )
        for r in records:
            writer.writerow(
                [
                    r["blind_id"],
                    r["network_id"],
                    r["parent_seed"],
                    r["reader"],
                    json.dumps(r["planted_claim"]),
                    json.dumps(r["claim"]),
                    r["task"]["policy_errors"],
                    r["task"]["minimax_errors"],
                    r["check"]["status"],
                    r["action"],
                    r["reader_evidence"]["queries"],
                ]
            )
    (out / "reader_compute.json").write_text(json.dumps(compute, indent=2) + "\n")
    print(json.dumps({"reader_metrics": metrics, "compute": compute}, indent=2))


def validate(receipt, panel):
    """Replay checker results and commitments against cached evidence, not just hashes."""
    if receipt.get("schema_version") != "1.0-reader" or receipt[
        "panel_sha256"
    ] != digest(panel):
        raise ValueError("Reader receipt panel mismatch")
    lookup = {n["id"]: n for n in panel["networks"] if n["split"] == "evaluation"}
    policies = {key: policy(arrays(n["weights"])) for key, n in lookup.items()}
    seen = set()
    for r in receipt["cases"]:
        n = lookup[r["network_id"]]
        p = policies[n["id"]]
        key = (n["id"], r["reader"])
        if key in seen:
            raise ValueError("Duplicate reader case")
        seen.add(key)
        prov = r["provenance"]
        if (
            r["network_sha256"] != n["network_sha256"]
            or r["committed_sha256"] != n["network_sha256"]
            or prov["parameter_evidence_sha256"] != n["network_sha256"]
            or prov["claim_sha256"] != digest(r["claim"])
            or prov["behavior_evidence_sha256"] != digest(list(p.values()))
            or prov["reader_evidence_sha256"] != digest(r["reader_evidence"])
        ):
            raise ValueError("Reader provenance mismatch")
        if (
            digest(check(p.__getitem__, r["claim"]).to_dict()) != digest(r["check"])
            or r["action"] != r["check"]["action"]
        ):
            raise ValueError("Reader checker replay mismatch")
        if (
            r["task"] != audit(p)
            or r["planted_claim"] != n["planted_claim"]
            or r["fault_mechanism"] != n["mechanism"]
        ):
            raise ValueError("Reader ground truth mismatch")
    expected = {(key, name) for key in lookup for name in receipt["config"]["readers"]}
    if seen != expected:
        raise ValueError("Missing or unexpected reader cases")
    expected_metrics = {
        name: summarize([r for r in receipt["cases"] if r["reader"] == name])
        for name in receipt["config"]["readers"]
    }
    if expected_metrics != receipt["metrics"]:
        raise ValueError("Reader metrics mismatch")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/readers.yaml")
    parser.add_argument("--device", choices=["cpu"], default="cpu")
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    if args.validate:
        validate(
            json.loads((ROOT / "experiments/reader_receipt.json").read_text()),
            load_panel(ROOT / "artifacts/network_panel.json"),
        )
        print("PASS: reader receipt replay")
    else:
        run(args.config)


if __name__ == "__main__":
    main()
