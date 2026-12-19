"""Exact probability of seeing a regression in a uniform sample without replacement."""

import math, statistics
from .common import table, require


def detection(n, k, regressions):
    if not (0 <= k <= n and 0 <= regressions <= n):
        raise ValueError("Out of range")
    return 1 - math.comb(n - regressions, k) / math.comb(n, k)


def run(out, records):
    edits = [
        dict(
            model=r["model"],
            case=r["blind_id"],
            new_errors=r["gate"]["new_policy_errors"],
        )
        for r in records
        if "gate" in r
    ]
    harmful = [r for r in edits if r["new_errors"]]
    require(len(harmful) == 10, "Wrong live cohort")
    rows = []
    summary = []
    for k in [16, 64, 256, 512, 1024, 4520]:
        probs = []
        for r in harmful:
            p = detection(4520, k, r["new_errors"])
            probs.append(p)
            rows.append(
                dict(
                    model=r["model"],
                    case=r["case"],
                    regressions=r["new_errors"],
                    boards=k,
                    p_detect=p,
                )
            )
        summary.append(
            dict(
                boards=k,
                mean_detection=statistics.mean(probs),
                minimum=min(probs),
                maximum=max(probs),
            )
        )
    table(out / "sampling.csv", rows)
    table(out / "summary.csv", summary)
