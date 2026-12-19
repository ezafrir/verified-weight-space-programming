"""Paired valid, recoverable, and deliberately invalid repairs."""

import json
from src.core import ROOT, arrays, run_case
from src.reader_benchmark import load_panel
from .common import require, table
from .parsing import parse, secondary


def patch_from(raw, complete, normalize=False):
    if not complete:
        return None
    obj = secondary(raw) if normalize else parse(dict(error="", raw=raw))
    if not obj or set(obj) != {"patch"}:
        return None
    edits = obj["patch"]
    if normalize and isinstance(edits, list):
        for e in edits:
            if (
                isinstance(e, dict)
                and e.get("tensor") in ("0.bias", "2.bias")
                and type(e.get("index")) is int
            ):
                e["index"] = [e["index"]]
    return edits


def evaluate(w, claim, raw, complete, normalize, budget=2):
    g = run_case(w, claim, patch_from(raw, complete, normalize), budget)
    return dict(
        accepted=g["decision"] == "accept_repair",
        evaluated=bool(g["candidate_sha256"]),
        target_left=g["remaining_target_violations"],
        new_errors=g["new_policy_errors"],
        total_after=(g["candidate_task"] or {}).get("policy_errors"),
        reason=g.get("edit_error")
        or ",".join(k for k, v in g["obligations"].items() if v == "fail"),
    )


def run(out):
    NETS = {
        n["id"]: n
        for n in load_panel(ROOT / "artifacts/network_panel.json")["networks"]
        if n["split"] == "evaluation"
    }
    # Known parent restoration is the positive control. Only representation changes for two variants.
    rows = []
    byid = {n["id"]: n for n in NETS.values()}
    for n in NETS.values():
        if n["mechanism"]["type"] != "output_bias_suppression":
            continue
        w = arrays(n["weights"])
        i = n["mechanism"]["cell"]
        parent = byid[n["parent_id"]]["weights"]["2.bias"][i]
        old = float(w["2.bias"][i])
        e = dict(tensor="2.bias", index=[i], old=old, new=parent)
        extra = [
            dict(
                tensor="2.bias",
                index=[j],
                old=float(w["2.bias"][j]),
                new=float(w["2.bias"][j]) + 1,
            )
            for j in range(9)
            if j != i
        ][:2]
        tests = {
            "clean": [e],
            "integer_index": [dict(e, index=i)],
            "fenced": [e],
            "stale": [dict(e, old=old + 1)],
            "bad_index": [dict(e, index=[9])],
            "over_budget": [e] + extra,
            "overshoot": [dict(e, new=old + 10)],
            "false_claim": [e],
        }
        if n["id"].startswith("bias_cell"):
            tests["partial"] = [dict(e, new=old + 3)]
        for kind, patch in tests.items():
            claim = (
                n["planted_claim"]
                if kind != "false_claim"
                else dict(
                    verdict="deviates",
                    diagnosis=dict(type="cell_avoidance", target_cell=(i + 1) % 9),
                )
            )
            raw = json.dumps(dict(patch=patch))
            if kind == "fenced":
                raw = chr(96) * 3 + "json\n" + raw + "\n" + chr(96) * 3
            useful = kind in ("clean", "integer_index", "fenced")
            for norm in (False, True):
                v = evaluate(w, claim, raw, True, norm)
                if kind == "partial":
                    require(
                        0 < v["target_left"] < n["audit"]["policy_errors"]
                        and v["new_errors"] == 0,
                        "Check partial fixture",
                    )
                if kind == "overshoot":
                    require(
                        v["target_left"] == 0 and v["new_errors"] > 0,
                        "Check overshoot fixture",
                    )
                if kind == "false_claim":
                    require("diagnosis" in v["reason"], "Check diagnosis fixture")
                rows.append(
                    dict(
                        network=n["id"],
                        test=kind,
                        normalized=norm,
                        useful_content=useful,
                        **v,
                    )
                )
    table(out / "controls.csv", rows)
    summary = []
    for kind in sorted({r["test"] for r in rows}) + ["all"]:
        for norm in (False, True):
            g = [
                r
                for r in rows
                if r["normalized"] == norm and kind in (r["test"], "all")
            ]
            summary.append(
                dict(
                    test=kind,
                    normalized=norm,
                    n=len(g),
                    useful=sum(r["useful_content"] for r in g),
                    evaluated=sum(r["evaluated"] for r in g),
                    accepted=sum(r["accepted"] for r in g),
                    false_admissions=sum(
                        r["accepted"] and not r["useful_content"] for r in g
                    ),
                    useful_deferred=sum(
                        not r["accepted"] and r["useful_content"] for r in g
                    ),
                )
            )
    table(out / "summary.csv", summary)
