"""Compare a retry with and without evidence of prior regressions."""

import random, json
from collections import Counter
from src.editor import editor_input
from src.core import run_case, digest, edit_candidate, policy
from verified_wsp.minimax import intended_moves
from .common import Replay, save, table
from .parsing import parse

EXPECTED = Counter({"gpt-6.2-sol": 4, "gpt-6.2-astra": 6})
ARMS = ("control", "feedback")


def prepare(records):
    # Freeze the cohort before asking any model to revise a patch.
    selected = [
        r
        for r in records
        if r.get("condition") == "weights"
        and r.get("gate", {}).get("decision") == "defer"
        and (r["gate"].get("new_policy_errors") or 0) > 0
    ]
    counts = Counter(r["model"] for r in selected)
    if counts != EXPECTED or len({(r["model"], r["blind_id"]) for r in selected}) != 10:
        raise SystemExit(
            f"Expected 4 Sol + 6 Astra unique harmful edits. Found {counts}. Check input."
        )
    jobs = []
    selected.sort(key=lambda r: (r["blind_id"], r["model"]))
    random.Random(42).shuffle(selected)
    for i, r in enumerate(selected):
        # This uses local weights and the saved diagnosis. No reader API call.
        w, claim, prompt = editor_input(r)
        old = r["gate"]
        patch = old["edit_claim"]
        replay = run_case(w, claim, patch, 2)
        for key in (
            "network_sha256",
            "candidate_sha256",
            "decision",
            "new_policy_errors",
            "remaining_target_violations",
            "original_task",
            "candidate_task",
        ):
            if old[key] != replay[key]:
                raise SystemExit(f"Baseline replay mismatch: {r['blind_id']} {key}")
        candidate, _ = edit_candidate(w, patch, 2)
        before, after = policy(w), policy(candidate)
        examples = []
        for s, move in before.items():
            allowed = intended_moves(s)
            if move in allowed and after[s] not in allowed:
                examples.append(
                    dict(
                        board=list(s.board),
                        turn=s.turn,
                        expected=list(allowed),
                        observed=after[s],
                    )
                )
                if len(examples) == 3:
                    break
        if not examples:
            raise SystemExit("Missing regression witnesses")
        new = old["new_policy_errors"]
        errors = old["candidate_task"]["policy_errors"]
        evidence = dict(
            new_errors=new,
            fixed=old["original_task"]["policy_errors"] + new - errors,
            remaining_target=old["remaining_target_violations"],
            newly_broken_boards=examples,
        )
        # Both requests start from the SAME ORIGINAL network. Neither sees
        # the other retry. Never show the healthy parent or planted label.
        common = (
            prompt
            + "\nYour previous proposal was rejected: "
            + json.dumps(patch)
            + "\nTry once more. Return a complete replacement patch against the "
            "ORIGINAL weights above. Do not stack edits. Keep the two-scalar limit. "
            "Return only the patch JSON.\n"
        )
        for arm in ARMS if i % 2 == 0 else ARMS[::-1]:
            extra = (
                "Verifier feedback: " + json.dumps(evidence)
                if arm == "feedback"
                else ""
            )
            messages = [
                dict(
                    role="system",
                    content="Return one nonempty JSON patch as instructed.",
                ),
                dict(role="user", content=common + extra),
            ]
            spec = dict(
                model=r["model"],
                case=r["blind_id"],
                repeat=r["repeat"],
                arm=arm,
                network=r["network_sha256"],
                max_tokens=4096,
                messages=messages,
            )
            jobs.append((spec, w, claim, old))
    return jobs


def run(out, records):
    answers = Replay("feedback", 20)
    rows = []
    for spec, w, claim, old in prepare(records):
        response = answers.take(spec)
        obj = parse(response)
        patch = obj.get("patch") if obj and set(obj) == {"patch"} else None

        gate = run_case(w, claim, patch, 2)

        gate["provenance"].update(
            reader=spec["model"],
            editor=spec["model"],
            editor_prompt_sha256=digest(spec["messages"]),
        )
        valid = gate["candidate_task"] is not None
        row = dict(
            model=spec["model"],
            case=spec["case"],
            arm=spec["arm"],
            decision=gate["decision"],
            valid=valid,
            failure=response["error"]
            or gate.get("edit_error")
            or ",".join(k for k, v in gate["obligations"].items() if v == "fail"),
            initial_new=old["new_policy_errors"],
            new=gate["new_policy_errors"],
            initial_remaining=old["remaining_target_violations"],
            remaining=gate["remaining_target_violations"],
            initial_errors=old["candidate_task"]["policy_errors"],
            errors=gate["candidate_task"]["policy_errors"] if valid else None,
            api_s=response["seconds"],
            usd_or_reserved=response["usd_or_reserved"],
        )

        rows.append(row)
    answers.finish()
    pairs = []
    for model, case in sorted({(r["model"], r["case"]) for r in rows}):
        arms = {r["arm"]: r for r in rows if (r["model"], r["case"]) == (model, case)}
        if len(arms) != 2:
            continue
        c, f = arms["control"], arms["feedback"]
        pair = dict(
            model=model, case=case, control=c["decision"], feedback=f["decision"]
        )
        # Negative values favor feedback. Invalid replies have no numeric score.
        for k in ("new", "remaining", "errors"):
            pair[k + "_delta"] = f[k] - c[k] if f["valid"] and c["valid"] else None
        pairs.append(pair)

    report = dict(
        pairs=len(pairs), valid_pairs=sum(p["errors_delta"] is not None for p in pairs)
    )
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        valid = [r for r in group if r["valid"]]
        report[arm] = dict(
            responses=len(group),
            valid=len(valid),
            accepted=sum(r["decision"] == "accept_repair" for r in group),
            reduced_regressions=sum(r["new"] < r["initial_new"] for r in valid),
            reduced_target=sum(r["remaining"] < r["initial_remaining"] for r in valid),
        )

    table(out / "trials.csv", rows)
    table(out / "pairs.csv", pairs)
    save(out / "summary.json", report)
