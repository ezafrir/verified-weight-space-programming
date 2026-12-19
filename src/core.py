"""CPU inference and evidence-bound gate. No network access or LLM dependency."""

import hashlib
import json
from pathlib import Path
import numpy as np
from verified_wsp.game import reachable_states
from verified_wsp.minimax import intended_moves, optimal_moves
from verified_wsp.checker import check, scope
from verified_wsp.diagnosis import Claim

ROOT = Path(__file__).resolve().parents[1]
SHAPES = {"0.weight": (32, 9), "0.bias": (32,), "2.weight": (9, 32), "2.bias": (9,)}


def digest(data):
    return hashlib.sha256(
        json.dumps(
            data, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def load_weights():
    data = json.loads((ROOT / "artifacts/reference_weights.json").read_text())
    return arrays(data["weights"])


def arrays(data):
    if set(data) != set(SHAPES):
        raise ValueError("Unexpected tensors")
    out = {k: np.asarray(data[k], dtype=np.float32) for k in SHAPES}
    if any(v.shape != SHAPES[k] or not np.isfinite(v).all() for k, v in out.items()):
        raise ValueError("Invalid weights")
    return out


def serial(w):
    return {k: v.tolist() for k, v in w.items()}


def weight_hash(w):
    return digest(serial(w))


def predict_states(w, states):
    w = arrays(w)
    states = tuple(states)
    if not states:
        return {}
    x = np.asarray([[v * s.turn for v in s.board] for s in states], dtype=np.float32)
    h = np.maximum(x @ w["0.weight"].T + w["0.bias"], 0)
    logits = h @ w["2.weight"].T + w["2.bias"]
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite inference")
    moves = np.where(x == 0, logits, -np.inf).argmax(1)
    return dict(zip(states, map(int, moves)))


def policy(w):
    return predict_states(w, reachable_states())


def audit(p):
    states = reachable_states()
    return {
        "n": len(states),
        "policy_errors": sum(p[s] not in intended_moves(s) for s in states),
        "minimax_errors": sum(p[s] not in optimal_moves(s) for s in states),
    }


def edit_candidate(w, patch, budget):
    """A data-only patch; no generated code is executed. Reject malformed or stale edits."""
    if not isinstance(patch, list) or not 0 < len(patch) <= budget:
        raise ValueError("Missing patch or exceeded sparsity budget")
    c = {k: v.copy() for k, v in w.items()}
    seen = set()
    for e in patch:
        if not isinstance(e, dict) or set(e) != {"tensor", "index", "old", "new"}:
            raise ValueError("Malformed patch")
        k = e["tensor"]
        ix = e["index"]
        if (
            k not in SHAPES
            or not isinstance(ix, list)
            or len(ix) != len(SHAPES[k])
            or any(type(i) is not int or not 0 <= i < n for i, n in zip(ix, SHAPES[k]))
        ):
            raise ValueError("Invalid tensor or index")
        key = (k, tuple(ix))
        if key in seen:
            raise ValueError("Duplicate parameter")
        seen.add(key)
        ix = tuple(ix)
        if any(
            type(e[z]) not in (int, float) or not np.isfinite(e[z])
            for z in ("old", "new")
        ):
            raise ValueError("Nonfinite or nonnumeric value")
        if float(w[k][ix]) != e["old"]:
            raise ValueError("Stale old value")
        if abs(e["new"]) > np.finfo(np.float32).max:
            raise ValueError("Out of float32 range")
        c[k][ix] = np.float32(e["new"])
        if c[k][ix] == w[k][ix]:
            raise ValueError("No-op edit")
    actual = {(k, tuple(map(int, ix))) for k in w for ix in np.argwhere(w[k] != c[k])}
    if actual != seen:
        raise ValueError("Actual diff differs from declaration")
    return c, len(actual)


def run_case(w, raw_claim, patch, budget=2):
    original_hash = weight_hash(w)
    p = policy(w)
    diagnosis = check(p.__getitem__, raw_claim).to_dict()
    rec = {
        "schema_version": "0.1-project",
        "network_sha256": original_hash,
        "provenance": {
            "reader": "scripted_control",
            "editor": "scripted_control",
            "claim_sha256": digest(raw_claim),
            "parameter_evidence_sha256": original_hash,
            "behavior_evidence_sha256": digest(list(p.values())),
            "ground_truth": "exhaustive reachable boards; minimax and tactical rules",
        },
        "risk_tiers": {"diagnosis": "medium", "repair": "high"},
        "claim": raw_claim,
        "edit_claim": patch,
        "obligations": {
            "diagnosis": "pass"
            if diagnosis["status"] == "verified"
            else "fail"
            if diagnosis["status"] == "contradicted"
            else "inconclusive",
            "parameter_diff": "not_run",
            "target_correction": "not_run",
            "preservation": "not_run",
        },
        "diagnosis_result": diagnosis,
        "original_task": audit(p),
        "candidate_task": None,
        "candidate_sha256": None,
        "parameters_changed": None,
        "new_policy_errors": None,
        "remaining_target_violations": None,
        "decision": "defer",
        "committed_sha256": original_hash,
    }
    if diagnosis["action"] == "retain_original":
        rec["decision"] = "retain_original"
        return rec
    if diagnosis["action"] != "authorize_edit":
        return rec
    try:
        c, n = edit_candidate(w, patch, budget)
        q = policy(c)
        rec["obligations"]["parameter_diff"] = "pass"
        rec["candidate_sha256"] = weight_hash(c)
        rec["parameters_changed"] = n
        rec["candidate_task"] = audit(q)
        claim = Claim.from_dict(raw_claim)
        remaining = sum(
            q[s] not in allowed for s in p if (allowed := scope(claim, s)) is not None
        )
        new = sum(
            p[s] in intended_moves(s) and q[s] not in intended_moves(s) for s in p
        )
        rec["remaining_target_violations"] = remaining
        rec["new_policy_errors"] = new
        rec["obligations"]["target_correction"] = "pass" if remaining == 0 else "fail"
        rec["obligations"]["preservation"] = "pass" if new == 0 else "fail"
        if all(v == "pass" for v in rec["obligations"].values()):
            rec["decision"] = "accept_repair"
            rec["committed_sha256"] = rec["candidate_sha256"]
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        rec["obligations"]["parameter_diff"] = "fail"
        rec["edit_error"] = str(exc)
    return rec
