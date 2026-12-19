"""Shared offline study utilities. Each key binds one answer to a complete request."""

import csv, json
from src.core import ROOT, digest


def require(ok, message):
    if not ok:
        raise ValueError(message)


def table(path, rows):
    require(rows, f"No rows for {path}")
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


class Replay:
    def __init__(self, study, count):
        self.data = json.loads(
            (ROOT / "replay" / f"{study}_responses.json").read_text(encoding="utf-8")
        )
        require(len(self.data) == count, f"Unexpected {study} record count")

    def take(self, spec):
        key = digest(spec)
        require(key in self.data, f"Missing, repeated, or changed request {key}")
        item = self.data.pop(key)
        require(
            all(spec[k] == v for k, v in item["request"].items()),
            "Request label mismatch",
        )
        return item["response"]

    def finish(self):
        require(not self.data, "Unused responses")


def recorded_usage():
    """Historical request metadata. CPU replay makes zero billable calls."""
    totals = []
    for study in ("model", "feedback", "budget"):
        data = json.loads((ROOT / "replay" / f"{study}_responses.json").read_text())
        for model in sorted(set(v["request"]["model"] for v in data.values())):
            g = [v["response"] for v in data.values() if v["request"]["model"] == model]
            totals.append(
                dict(
                    study=study,
                    model=model,
                    requests=len(g),
                    input_tokens=sum(x["input_tokens"] for x in g),
                    output_tokens=sum(x["output_tokens"] for x in g),
                    estimated_usd=round(
                        sum(x.get("usd", x.get("usd_or_reserved")) for x in g), 6
                    ),
                    cumulative_response_seconds=round(sum(x["seconds"] for x in g), 4),
                )
            )
    return totals
