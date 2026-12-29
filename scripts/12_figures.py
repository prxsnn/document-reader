"""Draw the README charts from the results files. No number is typed in by hand."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
INK, QUIET, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.edgecolor": GRID,
        "axes.labelcolor": QUIET,
        "xtick.color": QUIET,
        "ytick.color": QUIET,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.titlepad": 14,
        "legend.frameon": False,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
    }
)
RESULTS = Path("results")


def save(figure: plt.Figure, name: str) -> None:
    (RESULTS / "figures").mkdir(exist_ok=True)
    figure.savefig(RESULTS / "figures" / f"{name}.png")
    plt.close(figure)


def passing() -> None:
    """What passes without a person, and how much of it is wrong: one reader against two."""
    one, two = (
        json.loads((RESULTS / f"pdf_words_small-pdf{end}.json").read_text())["1% allowed"]
        for end in ("", "_both")
    )
    groups = [
        ("Known forms: numbers, dates, totals", "test", "numbers, guard"),
        ("Known forms: names, addresses", "test", "texts, guard"),
        ("New forms if the guard is off: numbers, dates, totals", "new", "numbers, no guard"),
    ]
    figure, axis = plt.subplots(figsize=(9, 5))
    ticks, at = [], 0.0
    for title, part, key in groups:
        axis.text(0, at + 0.1, title, color=INK, weight="bold", va="center")
        for name, data in (("Layout model alone", one), ("With the vision model", two)):
            at -= 0.75
            row = data[part][key]
            wrong = row["approved"] * row["error"]
            axis.barh(at, row["approved"] - wrong, height=0.55, color=BLUE)
            axis.barh(
                at, wrong, left=row["approved"] - wrong, height=0.55, color=ORANGE, ec="white"
            )
            note = f"{row['approved']:.0%} pass, {row['wrong']} of {row['passed']} wrong"
            note = note if row["passed"] else "none pass, no limit could be proved"
            axis.text(row["approved"] + 0.015, at, note, va="center")
            ticks.append((at, name))
        at -= 1.05
    axis.set_yticks(*zip(*ticks, strict=True))
    axis.set(xlim=(0, 1.42), ylim=(at + 0.55, 0.6))
    axis.set_title("What skips a person, on original PDFs")
    axis.set_xticks([0, 0.25, 0.5, 0.75, 1])
    axis.xaxis.set_major_formatter(PercentFormatter(1))
    axis.grid(axis="y", visible=False)
    axis.tick_params(axis="y", colors=INK, length=0)
    marks = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE)]
    axis.legend(marks, ["Right", "Wrong"], loc="upper center", bbox_to_anchor=(0.35, -0.08), ncol=2)
    save(figure, "passing")


def learning() -> None:
    """How fast a new form is learned from corrected documents."""
    lines = (RESULTS / "new-form-small-move.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    figure, axis = plt.subplots(figsize=(8, 3.6))
    at = range(len(rows))
    for key, name, color in (
        ("header", "Header fields", BLUE),
        ("line_item", "Whole lines", ORANGE),
    ):
        values = [row["new form"][key] for row in rows]
        axis.plot(at, values, color=color, lw=2, marker="o", ms=8, mec="white", mew=2, label=name)
        for x, value in zip(at, values, strict=True):
            under = key == "line_item"
            shift = (0, -18 if under else 10)
            axis.annotate(
                f"{value:.0%}", (x, value), shift, textcoords="offset points", ha="center"
            )
    axis.set_xticks(at, [str(row["corrected"]) for row in rows])
    axis.set(ylim=(-0.12, 1.12), xlabel="Corrected documents of the new form")
    axis.set_title("F1 on 50 other documents of a form that training never saw")
    axis.set_yticks([0, 0.25, 0.5, 0.75, 1])
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.grid(axis="x", visible=False)
    axis.legend(loc="lower right")
    save(figure, "learning")


def steps() -> None:
    """What each part of the rule adds, on known and on new forms."""
    table = json.loads((RESULTS / "hard_questions.json").read_text())
    table = table["what each part of the rule adds"]
    names = [name for name in table if name != "the service without the agreement rule"]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for axis, part in zip(axes, ("known forms", "new forms"), strict=True):
        for at, name in enumerate(names):
            row = table[name][part]
            wrong = row["wrong"] / row["of"] * row["pass"]
            axis.barh(-at, row["pass"] - wrong, height=0.6, color=BLUE)
            axis.barh(-at, wrong, left=row["pass"] - wrong, height=0.6, color=ORANGE, ec="white")
            note = f"{row['wrong']} of {row['of']:,} wrong"
            inside = row["pass"] > 0.7
            axis.text(
                0.02 if inside else row["pass"] + 0.02,
                -at,
                f"{row['pass']:.0%} pass, {note}",
                va="center",
                color="white" if inside else INK,
            )
        axis.set(xlim=(0, 1.1), title=part[0].upper() + part[1:])
        axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(axis="y", visible=False)
    axes[0].set_yticks([-at for at in range(len(names))], names)
    axes[0].tick_params(axis="y", labelcolor=INK)
    figure.tight_layout()
    save(figure, "steps")


if __name__ == "__main__":
    passing()
    steps()
    learning()
