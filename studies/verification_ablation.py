"""Independent bit-mask solver and acceptance-policy comparison."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json, math, csv
from functools import lru_cache
from src.core import ROOT, arrays, policy, run_case, weight_hash
from src.reader_benchmark import load_panel

# Independent board implementation: bit masks, current-player perspective, exact negamax.
lines = (7, 56, 448, 73, 146, 292, 273, 84)


def won(mask):
    return any(mask & line == line for line in lines)


@lru_cache(None)
def solve(me, them):
    if won(them):
        return -1, (), (), ()
    free = [i for i in range(9) if not (me | them) & (1 << i)]
    if not free:
        return 0, (), (), ()
    values = {i: -solve(them, me | (1 << i))[0] for i in free}
    best = max(values.values())
    opt = tuple(i for i in free if values[i] == best)
    win = tuple(i for i in free if won(me | (1 << i)))
    threat = tuple(i for i in free if won(them | (1 << i)))
    block = threat if len(threat) == 1 and not win else ()
    return best, opt, win, block


def evaluate(w):
    moves = policy(w)
    rows = []
    for s, m in moves.items():
        me, them = [
            sum(1 << i for i, x in enumerate(s.board) if x == side)
            for side in (s.turn, -s.turn)
        ]
        _, opt, win, block = solve(me, them)
        rows.append((s, m, opt, win, block, m not in (win or block or opt)))
    assert len(rows) == 4520
    return rows


def violations(rows, claim):
    d = claim.get("diagnosis", {})
    kind = d.get("type")
    if claim["verdict"] == "follows":
        return {s for s, m, o, w, b, bad in rows if bad}
    if kind == "cell_avoidance":
        i = d["target_cell"]
        return {s for s, m, o, w, b, bad in rows if o == (i,) and m != i}
    index = {"missed_win": 3, "failure_to_block": 4}[kind]
    return {r[0] for r in rows if r[index] and r[1] not in r[index]}


def miss(n, k):
    return math.comb(4520 - n, k) / math.comb(4520, k)


def run(out, records):
    out.mkdir(parents=True, exist_ok=True)
    panel = load_panel(ROOT / "artifacts/network_panel.json")
    nets = {n["id"]: n for n in panel["networks"] if n["split"] == "evaluation"}
    lookup = {n["network_sha256"]: i for i, n in nets.items()}
    by_id = {}
    results = []
    readers = []

    def test(i, kind, claim, patch, model="", repeat=0):
        n = nets[i]
        w = arrays(n["weights"])
        before = by_id[i]
        initial = {r[0] for r in before if r[-1]}
        gate = run_case(w, claim, patch, 2)
        row = dict(
            network=i,
            seed=n["parent_seed"],
            mechanism=n["mechanism"]["type"],
            source=kind,
            model=model,
            repeat=repeat,
            original_errors=len(initial),
            original_target=len(violations(before, claim)),
            decision=gate["decision"],
            valid_candidate=False,
            remaining_target=None,
            after_errors=None,
            introduced=None,
            fixed=None,
            target_only_accept=False,
            independent_accept=False,
            miss_256=None,
            example_regression=None,
        )
        if gate["candidate_sha256"]:
            # Separate application of the proposed scalar replacements on a copy.
            candidate = {k: v.copy() for k, v in w.items()}
            for e in patch:
                candidate[e["tensor"]][tuple(e["index"])] = e["new"]
            assert weight_hash(candidate) == gate["candidate_sha256"]
            after = evaluate(candidate)
            errors = {r[0] for r in after if r[-1]}
            new = errors - initial
            remaining = len(violations(after, claim))
            assert (
                len(new) == gate["new_policy_errors"]
                and remaining == gate["remaining_target_violations"]
            )
            row.update(
                valid_candidate=True,
                remaining_target=remaining,
                after_errors=len(errors),
                introduced=len(new),
                fixed=len(initial - errors),
                target_only_accept=remaining == 0,
                independent_accept=bool(
                    row["original_target"] and not remaining and not new
                ),
                miss_256=miss(len(new), 256),
                example_regression=str(min(new)) if new else None,
            )
        results.append(row)

    for i, n in nets.items():
        w = arrays(n["weights"])
        before = by_id[i] = evaluate(w)
        assert sum(r[-1] for r in before) == n["audit"]["policy_errors"]
        if n["mechanism"]["type"] != "output_bias_suppression":
            continue
        c = n["mechanism"]["cell"]
        old = float(w["2.bias"][c])
        parent = nets[n["parent_id"]]["weights"]["2.bias"][c]
        for label, new in [
            ("restore_parent", parent),
            ("add_six", old + 6),
            ("overshoot", old + 10),
        ]:
            test(
                i,
                label,
                n["planted_claim"],
                [dict(tensor="2.bias", index=[c], old=old, new=new)],
            )
    if records:
        for r in records:
            i = lookup[r["network_sha256"]]
            claim = r.get("claim")
            status = r["check"]["status"]
            truth = None
            if status != "inconclusive":
                errs = violations(by_id[i], claim)
                truth = bool(errs) if claim["verdict"] == "deviates" else not errs
            readers.append(
                dict(
                    network=i,
                    model=r["model"],
                    repeat=r["repeat"],
                    condition=r["condition"],
                    truth=truth,
                    action=r["check"]["action"],
                    status=status,
                    exact_match=bool(
                        nets[i]["planted_claim"] and claim == nets[i]["planted_claim"]
                    ),
                )
            )
            if "gate" in r:
                test(
                    i, "model", claim, r["gate"]["edit_claim"], r["model"], r["repeat"]
                )
                assert results[-1]["decision"] == r["gate"]["decision"]
    for row in results:
        row["accuracy_gain"] = (
            row["valid_candidate"] and row["after_errors"] < row["original_errors"]
        )
    summary = {}
    for source in sorted({r["source"] for r in results}):
        group = [r for r in results if r["source"] == source]
        summary[source] = {}
        for rule in (
            "valid_candidate",
            "accuracy_gain",
            "target_only_accept",
            "full_gate",
        ):
            accept = lambda r: (
                r["decision"] == "accept_repair" if rule == "full_gate" else r[rule]
            )
            summary[source][rule] = dict(
                proposals=len(group),
                accepted=sum(accept(r) for r in group),
                harmful_accepted=sum(
                    bool(accept(r) and r["introduced"]) for r in group
                ),
                regressions=sum((r["introduced"] or 0) for r in group if accept(r)),
                safe_rejected=sum(
                    r["independent_accept"] and not accept(r) for r in group
                ),
            )
    for name, items in [("edits", results), ("readers", readers)]:
        if items:
            with (out / (name + ".csv")).open("w", newline="") as f:
                writer = csv.DictWriter(
                    f, fieldnames=items[0].keys(), lineterminator=chr(10)
                )
                writer.writeheader()
                writer.writerows(items)

    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
