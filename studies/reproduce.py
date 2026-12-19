"""Recompute every study from saved replies and check against the publication tables."""

from src.core import ROOT, digest
from . import (
    model_comparison,
    verification_ablation,
    feedback,
    editing_budget,
    reliability,
    sampling_coverage,
)
from .common import save, require
from hashlib import sha256
import json


def fingerprint(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_inputs():
    hashes = json.loads((ROOT / "replay/manifest.json").read_text())
    for name, expected in hashes.items():
        require(fingerprint(ROOT / name) == expected, "Changed replay input: " + name)
    return hashes


def run():
    hashes = check_inputs()
    out = ROOT / "experiments/reproduced"
    print("Replaying the model comparison...", flush=True)
    records = model_comparison.run(out / "model_comparison")
    save(out / "receipts.json", records)
    for study in [
        verification_ablation,
        feedback,
        editing_budget,
        sampling_coverage,
        reliability,
    ]:
        name = study.__name__.split(".")[-1]
        print("Recomputing", name, flush=True)
        args = [] if study is reliability else [records]
        study.run(out / name, *args)
    from .common import recorded_usage, table

    table(out / "model_comparison" / "historical_usage.csv", recorded_usage())
    published = ROOT / "results"
    paths = sorted(
        p.relative_to(published)
        for p in published.glob("*/*")
        if p.suffix in (".json", ".csv")
    )
    require(len(paths) == 18, "Unexpected published results inventory")
    for path in paths:
        require(
            fingerprint(published / path) == fingerprint(out / path),
            f"Numerical result differs: {path}",
        )
    save(
        out / "trace.json",
        dict(
            input_hashes=hashes,
            receipts_sha256=digest(records),
            reproduced={str(path): fingerprint(out / path) for path in paths},
            api_calls=0,
        ),
    )
    print(f"PASS: {len(paths)} numerical files reproduced with zero service calls.")
