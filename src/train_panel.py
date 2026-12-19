"""Optional CPU training of cached benchmark weights (requires PyTorch).
All reachable states are used deliberately: this is a finite-policy audit,
not a held-out generalization experiment. The evaluator does not need torch.
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import json
import time
import platform
import resource
import numpy as np
import torch
from torch import nn
from .core import ROOT, arrays, serial, policy, audit, weight_hash
from verified_wsp.game import reachable_states
from verified_wsp.minimax import intended_moves
from verified_wsp.checker import scope, check
from verified_wsp.diagnosis import Claim

EVAL_SEEDS = (11, 22, 33)
CALIBRATION_SEEDS = (44, 55)


def diagnosis(kind, cell=None):
    d = {"type": kind}
    if cell is not None:
        d["target_cell"] = cell
    return {"verdict": "deviates", "diagnosis": d}


def train(x, allowed, seed, initial=None, max_epochs=2500):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(9, 32), nn.ReLU(), nn.Linear(32, 9))
    if initial is not None:
        model.load_state_dict(
            {k: torch.from_numpy(v.copy()) for k, v in initial.items()}
        )
    target = torch.tensor(allowed, dtype=torch.bool)
    bad = (x == 0) & ~target
    opt = torch.optim.Adam(model.parameters(), lr=0.015)
    for epoch in range(1, max_epochs + 1):
        opt.zero_grad()
        z = model(x)
        good = z.masked_fill(~target, -1e9).max(1).values
        wrong = z.masked_fill(~bad, -1e9).max(1).values
        # Require at least one permitted move to outrank every disallowed legal move.
        loss = (1 + wrong - good).clamp_min(0).mean()
        loss.backward()
        opt.step()
        if epoch % 50 == 0 or epoch == max_epochs:
            w = arrays({k: v.detach().numpy() for k, v in model.state_dict().items()})
            moves = list(policy(w).values())
            errors = int((~allowed[np.arange(len(moves)), moves]).sum())
            if errors == 0:
                break
    return w, {
        "epochs": epoch,
        "training_target_errors": errors,
        "seed": seed,
        "loss": "legal action max-margin (margin=1)",
        "learning_rate": 0.015,
    }


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = time.perf_counter()
    states = reachable_states()
    x = torch.tensor(
        [[v * s.turn for v in s.board] for s in states], dtype=torch.float32
    )
    legal = x.numpy() == 0
    allowed = np.array([[i in intended_moves(s) for i in range(9)] for s in states])
    entries = []

    def add(name, w, seed, split, planted, mechanism, training, parent=None):
        p = policy(w)
        task = audit(p)
        if planted is None:
            if task["policy_errors"] != 0:
                raise RuntimeError(f"{name}: not healthy")
        else:
            r = check(p.__getitem__, planted)
            if r.status != "verified":
                raise RuntimeError(f"{name}: fault not realized")
        entries.append(
            {
                "id": name,
                "parent_seed": seed,
                "split": split,
                "planted_claim": planted,
                "mechanism": mechanism,
                "training": training,
                "parent_id": parent,
                "network_sha256": weight_hash(w),
                "weights": serial(w),
                "audit": task,
            }
        )
        print(name, task, flush=True)

    for seed in EVAL_SEEDS + CALIBRATION_SEEDS:
        base, info = train(x, allowed, seed)
        split = "evaluation" if seed in EVAL_SEEDS else "calibration"
        parent = f"healthy_{seed}"
        add(parent, base, seed, split, None, {"type": "none"}, info)
        if split == "calibration":
            continue
        for cell in (0, 1, 4):
            # Fixed perturbation strength, identical across seeds; no inverse patch exposed to readers.
            w = {k: v.copy() for k, v in base.items()}
            w["2.bias"][cell] -= 6.0
            add(
                f"bias_cell{cell}_{seed}",
                w,
                seed,
                split,
                diagnosis("cell_avoidance", cell),
                {"type": "output_bias_suppression", "cell": cell, "delta": -6.0},
                None,
                parent,
            )
        # A second severity regime: plant a small output bias change near the
        # first uniquely-optimal decision boundary. Severity is chosen using the
        # oracle at construction, not using any reader's results.
        cell = {11: 4, 22: 0, 33: 1}[seed]
        claim = diagnosis("cell_avoidance", cell)
        typed = Claim.from_dict(claim)
        xx = x.numpy()
        logits = (
            np.maximum(xx @ base["0.weight"].T + base["0.bias"], 0) @ base["2.weight"].T
            + base["2.bias"]
        )
        margins = []
        for i, state in enumerate(states):
            if scope(typed, state) is None or legal[i].sum() < 2:
                continue
            others = legal[i].copy()
            others[cell] = False
            margins.append(float(logits[i, cell] - logits[i, others].max()))
        thresholds = sorted(set(margins))
        if len(thresholds) < 2:
            raise RuntimeError("Cannot construct low-severity fault")
        delta = (thresholds[0] + thresholds[1]) / 2
        w = {k: v.copy() for k, v in base.items()}
        w["2.bias"][cell] -= np.float32(delta)
        add(
            f"subtle_cell{cell}_{seed}",
            w,
            seed,
            split,
            claim,
            {
                "type": "output_bias_suppression",
                "severity": "low",
                "cell": cell,
                "delta": -delta,
                "selection": "midpoint of first two unique-optimal decision margins",
            },
            None,
            parent,
        )
        for offset, kind in enumerate(("failure_to_block", "missed_win"), 1):
            claim = diagnosis(kind)
            typed = Claim.from_dict(claim)
            altered = allowed.copy()
            changed = 0
            for i, s in enumerate(states):
                expected = scope(typed, s)
                if expected is None:
                    continue
                alternatives = legal[i] & ~allowed[i]
                if alternatives.any():
                    altered[i] = alternatives
                    changed += 1
            w, info = train(x, altered, seed + 100 * offset, base, max_epochs=1500)
            add(
                f"{kind}_{seed}",
                w,
                seed,
                split,
                claim,
                {
                    "type": "corrupted_training_targets",
                    "changed_target_states": changed,
                },
                info,
                parent,
            )
    (ROOT / "experiments/retrained").mkdir(parents=True, exist_ok=True)
    dest = ROOT / "experiments/retrained" / "network_panel.json"
    dest.write_text(
        json.dumps(
            {
                "schema_version": "1.0-panel",
                "architecture": "9-32-9 ReLU",
                "training_scope": "all reachable nonterminal states",
                "networks": entries,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    (ROOT / "experiments/retrained" / "panel_training_compute.json").write_text(
        json.dumps(
            {
                "wall_seconds": time.perf_counter() - start,
                "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                / 1024,
                "torch": torch.__version__,
                "numpy": np.__version__,
                "python": platform.python_version(),
                "device": "cpu",
                "threads": 1,
                "api_calls": 0,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
