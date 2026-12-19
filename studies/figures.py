"""Regenerate PNG and PDF figures from study results."""

from src.core import ROOT
import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root = ROOT / "docs" / "figures"
root.mkdir(parents=True, exist_ok=True)


def read(name):
    with (ROOT / "results" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


navy = "#193250"
teal = "#007A74"
red = "#BC153F"
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#B5C2CD",
        "text.color": navy,
        "axes.labelcolor": navy,
        "xtick.color": navy,
        "ytick.color": navy,
        "pdf.fonttype": 42,
    }
)


def finish(f, name):
    for ext in ["png", "pdf"]:
        f.savefig(
            root / (name + "." + ext), dpi=220, bbox_inches="tight", pad_inches=0.22
        )
    plt.close(f)


def title(f, main, sub):
    f.text(0.04, 0.95, main, fontsize=17, weight="bold")
    f.text(0.04, 0.89, sub, fontsize=11)


data = read("reliability/summary")
f, ax = plt.subplots(figsize=(10, 6))
f.subplots_adjust(left=0.30, right=0.94, top=0.76, bottom=0.1)
title(
    f,
    "Formatting changed which repairs passed",
    "Controlled tests on 12 networks   /   Each submission was evaluated twice.",
)
labels = {
    "clean": "Valid repair",
    "integer_index": "Integer bias index",
    "fenced": "Markdown wrapper",
    "false_claim": "Unsupported diagnosis",
    "bad_index": "Invalid index",
    "stale": "Stale weight value",
    "over_budget": "Too many edits",
    "partial": "Incomplete repair",
    "overshoot": "Introduced new errors",
}
for i, (test, label) in enumerate(labels.items()):
    for j in range(2):
        row = next(
            r for r in data if r["test"] == test and r["normalized"] == str(bool(j))
        )
        x = int(row["accepted"])
        y = -i + 0.17 - j * 0.34
        ax.barh(
            y,
            x,
            height=0.27,
            color=[navy, teal][j],
            label=None if i else ["Strict", "Normalized"][j],
        )
        ax.text(
            x + 0.15,
            y,
            f"{x}/{row['n']}",
            va="center",
            fontsize=9,
            color=[navy, teal][j],
        )
ax.set(
    yticks=[-i for i in range(9)],
    yticklabels=list(labels.values()),
    xlim=(0, 13.6),
    xlabel="Submissions accepted",
)
ax.set_xticks([0, 3, 6, 9, 12])
ax.tick_params(axis="y", length=0, pad=10)
ax.axhline(-2.5, color="#97ACBD", lw=1)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1), frameon=False, ncol=2)
finish(f, "reliability")
d = read("sampling_coverage/sampling")
summary = read("sampling_coverage/summary")
f, ax = plt.subplots(figsize=(10, 5.6))
f.subplots_adjust(left=0.12, right=0.95, top=0.75, bottom=0.15)
title(
    f,
    "A sample can miss a regression",
    "Probability of finding at least one new error   /   10 harmful edits, sampling without replacement",
)
x = [int(r["boards"]) for r in summary]
for reg in sorted({int(r["regressions"]) for r in d}, reverse=True):
    y = [float(r["p_detect"]) for r in d if int(r["regressions"]) == reg]
    ax.plot(
        x,
        y,
        color=red if reg == 10 else "#BBCAD3",
        lw=2.5 if reg == 10 else 1.3,
        label="Edit with 10 new errors" if reg == 10 else None,
    )
ax.plot(
    x,
    [float(r["mean_detection"]) for r in summary],
    color=navy,
    lw=3,
    marker="o",
    label="Mean across 10 edits",
)
ax.set_xscale("log", base=2)
ax.set_xticks(x, labels=[f"{n:,}" for n in x])
ax.minorticks_off()
ax.set(
    ylim=(0, 1.04), xlabel="Boards tested (log scale)", ylabel="Detection probability"
)
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.grid(axis="y", alpha=0.25)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False)
finish(f, "coverage")
d = read("editing_budget/summary")
if all(int(r["attempted"]) == 6 for r in d):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    fig.subplots_adjust(top=0.73, bottom=0.15, wspace=0.32)
    title(
        fig,
        "Repair outcomes by permitted edit count",
        "Means over valid candidates only. Labels give valid attempts out of six.",
    )
    for a, col, lab in zip(
        axes,
        ["mean_fixed_percent", "mean_new_errors"],
        ["Original target errors fixed (%)", "New errors (boards)"],
    ):
        for i, r in enumerate(d):
            h = float(r[col] or 0)
            a.bar(i, h, color=[teal, navy][int(a is axes[1])], width=0.6)
            a.annotate(
                r["valid"] + "/6",
                (i, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
            )
        a.set_xticks(range(4), labels=[r["budget"] for r in d])
        a.set_xlabel("Maximum scalar edits")
        a.set_ylabel(lab)
        a.set_ylim(bottom=0, top=max(1, a.get_ylim()[1] * 1.15))
    finish(fig, "budget")
