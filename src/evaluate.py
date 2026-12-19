"""Course CPU entry point: scripted gate, reader baselines and offline studies."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import argparse
import json
import time
import resource
from pathlib import Path
from .benchmark import run as run_gate
from .reader_benchmark import run as run_readers
from .core import ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", choices=["cpu"], default="cpu")
    args = parser.parse_args()
    spec = json.loads(Path(args.config).read_text())
    start = time.perf_counter()
    run_gate(args.config, args.device)
    if spec.get("reader_config"):
        run_readers(spec["reader_config"])
    if spec.get("replay_studies"):
        from studies.reproduce import run as run_studies

        run_studies()
    out = ROOT / "experiments" / "evaluation_compute.json"
    out.write_text(
        json.dumps(
            {
                "device": "cpu",
                "wall_seconds": time.perf_counter() - start,
                "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                / 1024,
                "gpu_hours": 0,
                "api_calls": 0,
                "api_cost_usd": 0,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
