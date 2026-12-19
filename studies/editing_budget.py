"""Compare permitted scalar counts, reusing the original six budget-two trials."""

from src.editor import editor_input
from src.core import run_case, digest, policy, edit_candidate
from verified_wsp.checker import scope
from verified_wsp.diagnosis import Claim
from .common import table, Replay, require
from .reliability import patch_from
import random, statistics

LIMIT = 4096
MODEL = "gpt-6.2-astra"
SYSTEM = "Return one nonempty JSON patch as instructed."


def jobs(records):
    group = [
        r
        for r in records
        if r["model"] == MODEL
        and r["condition"] == "weights"
        and r["blind_id"]
        in {"net_005", "net_007", "net_008", "net_010", "net_017", "net_019"}
    ]
    require(len(group) == 6 and LIMIT == 4096, "Unexpected cohort or token limit")
    todo = []
    for r in group:
        w, c, original = editor_input(r)
        require(
            c["diagnosis"]["type"] in ("missed_win", "failure_to_block"),
            "Unexpected verified claim",
        )
        for b in (2, 4, 8, 16):
            prompt = original
            if b != 2:
                require(
                    original.count("at most 2 scalar")
                    == original.count("one or two distinct")
                    == 1,
                    "Prompt changed",
                )
                prompt = original.replace(
                    "at most 2 scalar", f"at most {b} scalar"
                ).replace("one or two distinct", f"between 1 and {b} distinct")
                require(
                    "one or two" not in prompt and "at most 2 scalar" not in prompt,
                    "Residual constraint",
                )
            messages = [
                dict(role="system", content=SYSTEM),
                dict(role="user", content=prompt),
            ]
            if b == 2:
                require(
                    digest(messages) == r["gate"]["provenance"]["editor_prompt_sha256"],
                    "Baseline prompt mismatch",
                )
            spec = dict(
                model=MODEL,
                budget=b,
                case=r["blind_id"],
                messages=messages,
                max_tokens=LIMIT,
            )
            todo.append((r, w, c, spec))
    random.Random(1729).shuffle(todo)
    return sorted(todo, key=lambda j: j[3]["budget"] != 2)


def score(r, w, c, b, answer):
    patch = patch_from(answer["raw"], answer["complete"])
    g = run_case(w, c, patch, b)
    base = r["gate"]
    if b == 2:
        for key in [
            "decision",
            "candidate_sha256",
            "new_policy_errors",
            "remaining_target_violations",
        ]:
            require(g[key] == base[key], f"Baseline mismatch {key}")
    original = g["diagnosis_result"]["violations"]
    fixed = None
    if g["candidate_sha256"]:
        before = policy(w)
        after = policy(edit_candidate(w, patch, b)[0])
        claim = Claim.from_dict(c)
        fixed = sum(
            before[s] not in a and after[s] in a
            for s in before
            if (a := scope(claim, s)) is not None
        )
    return dict(
        case=r["blind_id"],
        budget=b,
        complete=answer["complete"],
        stop=answer["stop"],
        evaluated=bool(g["candidate_sha256"]),
        accepted=g["decision"] == "accept_repair",
        changed=g["parameters_changed"],
        target_before=original,
        original_target_fixed=fixed,
        fixed_percent=None if fixed is None else 100 * fixed / original,
        remaining=g["remaining_target_violations"],
        new_errors=g["new_policy_errors"],
        errors_after=(g["candidate_task"] or {}).get("policy_errors"),
        failure=g.get("edit_error")
        or ",".join(k for k, v in g["obligations"].items() if v == "fail"),
        seconds=answer.get("seconds"),
        estimated_usd=answer.get("usd"),
    )


def report(rows, out):
    table(out / "trials.csv", rows)
    summaries = []
    for b in (2, 4, 8, 16):
        group = [r for r in rows if r["budget"] == b]
        valid = [r for r in group if r["evaluated"]]
        summaries.append(
            dict(
                budget=b,
                attempted=len(group),
                pending=6 - len(group),
                valid=len(valid),
                accepted=sum(r["accepted"] for r in group),
                mean_fixed_percent=statistics.mean(r["fixed_percent"] for r in valid)
                if valid
                else None,
                mean_new_errors=statistics.mean(r["new_errors"] for r in valid)
                if valid
                else None,
            )
        )
    table(out / "summary.csv", summaries)


def run(out, records):
    answers = Replay("budget", 18)
    rows = []
    for r, w, c, spec in jobs(records):
        b = spec["budget"]
        if b == 2:
            answer = dict(
                raw=r["raw_editor_reply"],
                complete=r["editor_complete"],
                stop="historical",
            )
        else:
            answer = answers.take(spec)
        rows.append(score(r, w, c, b, answer))
    answers.finish()
    report(rows, out)
