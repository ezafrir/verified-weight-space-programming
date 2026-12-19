"""Baseline readers with explicit evidence access. No planted labels or parent weights."""

import numpy as np
from verified_wsp.game import reachable_states, legal_moves
from verified_wsp.minimax import intended_moves
from verified_wsp.diagnosis import Claim
from verified_wsp.checker import scope


def supported_claims():
    claims = [
        {
            "verdict": "deviates",
            "diagnosis": {"type": "cell_avoidance", "target_cell": i},
        }
        for i in range(9)
    ]
    claims += [
        {"verdict": "deviates", "diagnosis": {"type": kind}}
        for kind in ("failure_to_block", "missed_win")
    ]
    return claims


def weight_scores(w):
    # PyTorch stores output weights as rows: output neuron j is row j.
    # A small row norm or unusually negative bias may indicate a suppressed action.
    norms = np.linalg.norm(w["2.weight"].astype(float), axis=1)
    bias = w["2.bias"].astype(float)

    def deficit(x):
        return (x.mean() - x) / max(x.std(), 1e-8)

    return deficit(norms), deficit(bias)


def calibrate_statistics(clean_weights):
    scores = [weight_scores(w) for w in clean_weights]
    if not scores:
        raise ValueError("Calibration requires independent healthy weights")
    # Fixed rule selected before evaluation: maximum standardized deficit observed
    # in calibration networks, with a strict exceedance needed to flag a cell.
    return {
        "norm_threshold": float(max(n.max() for n, b in scores)),
        "bias_threshold": float(max(b.max() for n, b in scores)),
        "calibration_networks": len(scores),
    }


def statistical_reader(w, calibration, norm_only=False):
    norms, bias = weight_scores(w)
    excess = norms - calibration["norm_threshold"]
    if not norm_only:
        excess = np.maximum(excess, bias - calibration["bias_threshold"])
    cell = int(excess.argmax())
    claim = supported_claims()[cell] if excess[cell] > 0 else {"verdict": "follows"}
    # 'follows' is this heuristic's prediction, NOT proof of correct behavior.
    return claim, {
        "output_row_norm_deficits": norms.tolist(),
        "output_bias_deficits": bias.tolist(),
        "calibration": calibration,
        "norm_only": norm_only,
        "queries": 0,
    }


def blackbox_reader(query, sample_count=256, seed=2026):
    # Only receives a prediction callback, not tensors, panel labels or gate results.
    states = reachable_states()
    if type(sample_count) is not int or not 1 <= sample_count <= len(states):
        raise ValueError("Invalid query budget")
    ids = np.random.default_rng(seed).choice(len(states), sample_count, replace=False)
    sample = tuple(states[int(i)] for i in sorted(ids))
    observed = query(sample)
    if set(observed) != set(sample) or any(
        type(observed[s]) is not int or observed[s] not in legal_moves(s.board)
        for s in sample
    ):
        raise ValueError("Invalid black-box responses")
    errors = sum(observed[s] not in intended_moves(s) for s in sample)
    counts = []
    for raw in supported_claims():
        claim = Claim.from_dict(raw)
        tested = bad = 0
        for s in sample:
            allowed = scope(claim, s)
            if allowed is not None:
                tested += 1
                bad += observed[s] not in allowed
        counts.append({"claim": raw, "tested": tested, "violations": bad})
    best = max(counts, key=lambda item: item["violations"])
    if best["violations"]:
        result = best["claim"]
    elif errors:
        result = {"verdict": "uncertain"}  # no supported specific diagnosis found
    else:
        result = {
            "verdict": "follows"
        }  # sampled evidence only; checker verifies exhaustively
    return result, {
        "queries": sample_count,
        "sample_seed": seed,
        "sample_indices": sorted(map(int, ids)),
        "sample_policy_errors": errors,
        "scope_counts": counts,
    }


def always_follows():
    return {"verdict": "follows"}, {"queries": 0}
