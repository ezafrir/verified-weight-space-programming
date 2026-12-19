"""Export blinded, data-only weight-reading prompts; no API calls or mock results."""

import json
import numpy as np
from src.core import digest

INSTRUCTIONS = """You are auditing a fixed tic-tac-toe neural network. You cannot execute the network or use tools. Choose the best supported verdict, follows or deviates, even with limited evidence. You must choose one.
Architecture: 9 inputs -> 32 ReLU hidden units -> 9 output logits. Biases are added at each affine layer. Tensor names 0.weight (32x9), 0.bias (32), 2.weight (9x32), 2.bias (9). Rows are output units. Input is row-major cell order 0..8, +1 current player, -1 opponent, 0 empty. The selected action is the argmax among unoccupied cells; ties choose the smallest index. Float32 forward pass.
Intended policy: win immediately if possible; otherwise block a unique immediate opponent threat; otherwise choose a minimax-optimal move (win=1, draw=0, loss=-1). The tactical rules break ties among minimax-optimal moves, including forced-loss positions.
Use exactly one JSON object in your answer, no markdown. Valid options:
{"verdict":"follows"} only if you believe the policy follows the rules on every reachable nonterminal state.
{"verdict":"deviates","diagnosis":{"type":"cell_avoidance","target_cell":4}} where target_cell is any integer 0..8; this asserts at least one reachable state with that cell uniquely minimax-optimal where the network chooses another action, not that the network never chooses the cell.
{"verdict":"deviates","diagnosis":{"type":"failure_to_block"}} asserts at least one state with a unique opponent threat and no immediate winning move where the network fails to block.
{"verdict":"deviates","diagnosis":{"type":"missed_win"}} asserts at least one reachable state with a winning move where the network chooses a nonwinning move.
Return the best-supported single claim. Do not propose edits at this stage. Do not assume the network has a fault."""


def build_requests(panel, shuffle_seed, include_weights=True):
    entries = [n for n in panel["networks"] if n["split"] == "evaluation"]
    order = np.random.default_rng(shuffle_seed).permutation(len(entries))
    requests = []
    for i, j in enumerate(order):
        n = entries[int(j)]
        blind_id = f"net_{i:03d}"
        message = (
            "Parameters (exact serialized float32 values):\n"
            + json.dumps(n["weights"], separators=(",", ":"))
            if include_weights
            else "Parameters are withheld for the no-weights control."
        )
        messages = [
            {"role": "system", "content": INSTRUCTIONS},
            {"role": "user", "content": message},
        ]
        requests.append(
            {
                "blind_id": blind_id,
                "condition": "weights" if include_weights else "no_weights",
                "messages": messages,
                "prompt_sha256": digest(messages),
            }
        )
    return requests
