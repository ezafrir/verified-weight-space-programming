"""Regenerate diagnoses, gate decisions and recovery metrics from frozen model replies."""

import json
import numpy as np
from src.core import ROOT, arrays, policy, audit, digest, run_case
from src.reader_benchmark import load_panel
from src.llm_prompts import build_requests
from src.editor import editor_input
from verified_wsp.checker import check
from .common import table, save, Replay
from .parsing import parse, secondary

MODELS = ["claude-opus-5-5", "gpt-6.2-sol", "gpt-6.2-astra"]


def compare(row, rec, net, parents):

    # Import the existing function that safely applies a proposed
    # numerical modification to a copy of the original network.
    from src.core import edit_candidate

    # Retrieve the known fault mechanism for later analysis.
    # This information is never provided to the language model.
    mech = net["mechanism"]

    # Separate subtle bias faults from larger bias faults.
    row["mechanism"] = "subtle_bias" if mech.get("severity") == "low" else mech["type"]

    # Record the underlying network and training seed.
    row["network"] = net["id"]
    row["seed"] = net["parent_seed"]

    # Convert the original network parameters to NumPy arrays.
    w = arrays(net["weights"])

    # Attempt secondary parsing only for completed API responses.
    claim = secondary(rec["raw_reply"]) if rec["reader_complete"] else None

    # Independently verify the normalized diagnosis.
    norm = check(policy(w).__getitem__, claim)

    # Store the secondary verification result separately.
    row["normalized_reader"] = norm.status

    # Did the normalized diagnosis identify the exact planted fault?
    row["normalized_exact"] = bool(claim and claim == net["planted_claim"])

    # Initialize the remaining columns.
    # Some observations will never reach the editing stage.
    row.update(
        normalized_edit=None,
        exact_parent=None,
        parent_move_diffs=None,
        parameters_left=None,
        parameter_values=None,
    )

    # Stop here if no editor response was generated.
    if "gate" not in rec or not rec["editor_complete"]:
        return

    # Parse a separate copy of the editor's original response.
    obj = secondary(rec["raw_editor_reply"])

    # Only accept an object containing exactly one patch field.
    patch = obj["patch"] if obj and set(obj) == {"patch"} else None

    if isinstance(patch, list):
        for e in patch:
            # A bias tensor is one-dimensional.
            # An integer index can therefore be unambiguously
            # converted to the required one-element list.
            if (
                isinstance(e, dict)
                and e.get("tensor") in ("0.bias", "2.bias")
                and type(e.get("index")) is int
            ):
                e["index"] = [e["index"]]

    # Run the entire verification harness again.
    # Normalization never bypasses behavioral verification.
    g = run_case(w, rec["claim"], patch, 2)

    # Record the secondary decision independently.
    row["normalized_edit"] = g["decision"]

    # Preserve the verification evidence for the secondary evaluation.
    rec["secondary_check"] = {
        k: g[k]
        for k in (
            "decision",
            "obligations",
            "remaining_target_violations",
            "new_policy_errors",
        )
    }

    # A structurally invalid patch cannot produce a candidate network.
    # A network without a parent cannot be compared to a healthy parent.
    if not g["candidate_sha256"] or not net.get("parent_id"):
        return

    # Construct the edited network without changing the original.
    candidate, _ = edit_candidate(w, patch, 2)

    # Retrieve the original healthy parent network.
    parent = parents[net["parent_id"]]

    # Count every parameter that still differs from the healthy parent.
    row["parameters_left"] = sum(
        int(np.count_nonzero(candidate[k] != parent[k])) for k in w
    )

    # Exact recovery requires every stored parameter to match.
    row["exact_parent"] = row["parameters_left"] == 0

    # Execute both networks on all reachable nonterminal boards.
    a = policy(candidate)
    b = policy(parent)

    # Count boards on which the two networks select different moves.
    row["parent_move_diffs"] = sum(a[s] != b[s] for s in a)

    values = []

    for e in patch:
        k = e["tensor"]
        ix = tuple(e["index"])

        x = float(candidate[k][ix])
        y = float(parent[k][ix])

        values.append(
            {
                "tensor": k,
                "index": ix,
                "proposed": e["new"],
                "stored": x,
                "parent": y,
                "abs_error": abs(x - y),
                "exact": x == y,
            }
        )

    row["parameter_values"] = json.dumps(values)


def run(out):
    answers = Replay("model", 165)

    def fetch(model, i, stage, messages):
        return answers.take(
            dict(
                model=model,
                stage=stage,
                case=i,
                repeat=0,
                messages=messages,
                max_tokens=4096,
            )
        )

    panel = load_panel(ROOT / "artifacts/network_panel.json")
    seed = json.loads((ROOT / "config/readers.yaml").read_text())["shuffle_seed"]
    nets = [n for n in panel["networks"] if n["split"] == "evaluation"]
    order = np.random.default_rng(seed).permutation(len(nets))
    arms = [build_requests(panel, seed, b) for b in (True, False)]

    parents = {n["id"]: arrays(n["weights"]) for n in nets if not n.get("parent_id")}

    rows = []
    receipts = []
    for i, index in enumerate(order):
        n = nets[int(index)]
        moves = policy(arrays(n["weights"]))
        errors = audit(moves)["policy_errors"]
        for model in MODELS:
            for arm in arms:
                q = arm[i]
                response = fetch(model, i, "reader", q["messages"])
                claim = parse(response)
                valid = claim and claim.get("verdict") in ("follows", "deviates")
                result = check(moves.__getitem__, claim if valid else None)
                why = response["error"] or (
                    "invalid_or_abstained"
                    if not valid
                    else result.reason or result.status
                )
                row = dict(
                    model=model,
                    case=q["blind_id"],
                    condition=q["condition"],
                    repeat=0,
                    policy_errors=errors,
                    reader_usd=response["usd"],
                    editor_usd=None,
                    reader_s=response["seconds"],
                    verdict=(claim or {}).get("verdict"),
                    status=result.status,
                    action=result.action,
                    outcome=why,
                    exact_planted=int(
                        bool(errors and valid and claim == n["planted_claim"])
                    ),
                    editor_s=None,
                    repair="not_attempted",
                    failure="",
                    remaining=None,
                    new_errors=None,
                )
                rec = {k: q[k] for k in ("blind_id", "condition", "prompt_sha256")}
                rec.update(
                    model=model,
                    network_sha256=n["network_sha256"],
                    claim=claim,
                    check=result.to_dict(),
                    raw_reply=response["raw"],
                    repeat=0,
                    reader_complete=not response["error"],
                )
                if q["condition"] == "weights" and result.action == "authorize_edit":
                    w, _, prompt = editor_input(rec)
                    messages = [
                        dict(
                            role="system",
                            content="Return one nonempty JSON patch as instructed.",
                        ),
                        dict(role="user", content=prompt),
                    ]
                    edit = fetch(model, i, "editor", messages)
                    obj = parse(edit)
                    patch = obj["patch"] if obj and set(obj) == {"patch"} else None
                    gate = run_case(w, claim, patch, 2)
                    gate["provenance"].update(
                        reader=model,
                        editor=model,
                        editor_prompt_sha256=digest(messages),
                    )
                    row.update(
                        editor_usd=edit["usd"],
                        editor_s=edit["seconds"],
                        repair=gate["decision"],
                        failure=edit["error"]
                        or gate.get("edit_error")
                        or ",".join(
                            k for k, v in gate["obligations"].items() if v == "fail"
                        ),
                        remaining=gate["remaining_target_violations"],
                        new_errors=gate["new_policy_errors"],
                    )
                    rec.update(
                        editor_complete=not edit["error"],
                        gate=gate,
                        raw_editor_reply=edit["raw"],
                    )
                compare(row, rec, n, parents)
                rows.append(row)
                receipts.append(rec)
    answers.finish()
    table(out / "trials.csv", rows)
    recovery = [
        "model",
        "case",
        "network",
        "repair",
        "normalized_edit",
        "exact_parent",
        "parent_move_diffs",
        "parameters_left",
        "parameter_values",
    ]
    table(
        out / "parameter_recovery.csv",
        [{k: r[k] for k in recovery} for r in rows if r["editor_s"] is not None],
    )
    totals = []
    for model in MODELS:
        for cond in ["weights", "no_weights"]:
            g = [r for r in rows if (r["model"], r["condition"]) == (model, cond)]
            faulty = [r for r in g if r["policy_errors"]]
            healthy = [r for r in g if not r["policy_errors"]]
            totals.append(
                dict(
                    model=model,
                    condition=cond,
                    trials=len(g),
                    conclusive=sum(r["status"] != "inconclusive" for r in g),
                    faulty=len(faulty),
                    detected=sum(r["action"] == "authorize_edit" for r in faulty),
                    exact=sum(r["exact_planted"] for r in g),
                    false_alarm=sum(r["verdict"] == "deviates" for r in healthy),
                    missed=sum(r["verdict"] == "follows" for r in faulty),
                    healthy_verified=sum(r["status"] == "verified" for r in healthy),
                    attempted=sum(r["editor_s"] is not None for r in g),
                    accepted=sum(r["repair"] == "accept_repair" for r in g),
                    normalized_accepted=sum(
                        r["normalized_edit"] == "accept_repair" for r in g
                    ),
                )
            )
    table(out / "summary.csv", totals)
    baseline = json.loads((ROOT / "experiments/reader_metrics.json").read_text())
    table(
        out / "reader_baselines.csv", [dict(method=k, **v) for k, v in baseline.items()]
    )
    save(out / "by_mechanism.json", by_mechanism(rows))
    return receipts


def by_mechanism(rows):
    comparison = []

    # Identify every model, evidence condition and fault combination.
    groups = sorted({(r["model"], r["condition"], r["mechanism"]) for r in rows})

    for model, arm, kind in groups:
        # Select observations belonging to this experimental group.
        group = [
            r
            for r in rows
            if (r["model"], r["condition"], r["mechanism"]) == (model, arm, kind)
        ]

        comparison.append(
            {
                # Experimental identifiers.
                "model": model,
                "condition": arm,
                "mechanism": kind,
                "n": len(group),
                # Strict reader performance.
                "verified": sum(r["status"] == "verified" for r in group),
                # Reader performance after format normalization.
                "normalized": sum(r["normalized_reader"] == "verified" for r in group),
                # Number of editor requests actually attempted.
                "attempted": sum(r["editor_s"] is not None for r in group),
                # Repairs accepted under the original strict protocol.
                "accepted": sum(r["repair"] == "accept_repair" for r in group),
                # Repairs accepted after secondary normalization.
                "normalized_accepted": sum(
                    r["normalized_edit"] == "accept_repair" for r in group
                ),
                # Candidates that restored every original parameter.
                "exact": sum(r["exact_parent"] is True for r in group),
                # Candidates that reproduced every healthy parent move.
                "identical_moves": sum(r["parent_move_diffs"] == 0 for r in group),
                # Estimated reader and editor costs for this group.
                "usd": sum(r["reader_usd"] + (r["editor_usd"] or 0) for r in group),
            }
        )

    return comparison
