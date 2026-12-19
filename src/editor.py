"""Export an editor prompt or evaluate a proposed patch with both WSP gates."""

import json

import numpy as np

from src.core import ROOT, arrays, policy
from src.llm_prompts import build_requests
from src.reader_benchmark import load_panel
from verified_wsp.checker import check

BUDGET = 2


def editor_input(receipt):
    panel = load_panel(ROOT / "artifacts/network_panel.json")
    seed = json.loads((ROOT / "config/readers.yaml").read_text())["shuffle_seed"]
    requests = build_requests(panel, seed)
    indices = {r["blind_id"]: i for i, r in enumerate(requests)}
    i = indices[receipt["blind_id"]]
    entries = [n for n in panel["networks"] if n["split"] == "evaluation"]
    network = entries[np.random.default_rng(seed).permutation(len(entries))[i]]
    if (
        receipt["condition"] != "weights"
        or receipt["prompt_sha256"] != requests[i]["prompt_sha256"]
        or receipt["network_sha256"] != network["network_sha256"]
    ):
        raise ValueError("Reader receipt does not match this panel and weights prompt.")
    claim = receipt["claim"]
    weights = arrays(network["weights"])
    diagnosis = check(policy(weights).__getitem__, claim)
    if diagnosis.action != "authorize_edit":
        raise ValueError("The diagnosis must pass Gate 1 before attempting a repair.")

    setup = (
        requests[i]["messages"][0]["content"]
        .split("Use exactly one JSON object in your answer", 1)[0]
        .split("\n", 1)[1]
    )
    evidence = json.dumps(
        {
            "claim": claim,
            "tested": diagnosis.tested,
            "violations": diagnosis.violations,
            "witnesses": diagnosis.witnesses,
        },
        separators=(",", ":"),
    )
    prompt = f"""Propose a direct weight edit to a fixed tic-tac-toe network.
{setup}
An independent checker verified this diagnosis. Witness boards use 1 for X,
-1 for O and 0 for empty. The turn is 1 for X or -1 for O.
{evidence}

Propose at most {BUDGET} scalar replacements. Fix every violation of the
diagnosed behavior and preserve policy correctness on every board that
was correct before. Keep the architecture. Do not run tools or train the
network. Use only the supplied evidence. The checker will evaluate your
proposal independently.

Return only a JSON object with one key "patch". Its value is a list.
Each item has keys "tensor", "index", "old", and "new". Use zero-based
indices in a list and copy the exact old value from the supplied tensor.
You must propose one or two distinct scalar changes. An empty list is invalid.

{requests[i]["messages"][1]["content"]}
"""
    return weights, claim, prompt
