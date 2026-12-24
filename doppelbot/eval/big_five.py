"""Compare Big Five scores of a person, their Doppelbot and baseline models.

    uv run python -m doppelbot.eval.big_five path/to/scores --human Augusto
    uv run python -m doppelbot.eval.big_five path/to/scores --human Augusto --human-label "Human"

Input: one CSV per trait (the trait name is the file name, optionally followed by
the person's name, e.g. "Neuroticismo Augusto.csv"). Rows are the trait's facets,
the first column names the facet and every other column is one respondent:

    category,Augusto,Doppelbot,Llama
    Simpatia,18,17,13
    ...

A trait's score is the mean of its facet scores. The report lists each trait per
respondent, the absolute gap to the human and the Euclidean distance over the
five traits (lower = closer personality). Charts are written as PNG.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config

TRAITS_EN = {
    "Abertura à Experiência": "Openness",
    "Consciência": "Conscientiousness",
    "Extroversão": "Extraversion",
    "Afabilidade": "Agreeableness",
    "Neuroticismo": "Neuroticism",
}
TRAIT_ORDER = list(TRAITS_EN.values())

# Categorical slots in fixed order: an entity keeps its color in every chart.
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, INK_SECONDARY, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"


def trait_from_filename(path: Path, human: str) -> str:
    """'NeuroticismoAugusto.csv' -> 'Neuroticismo'. File names may carry only part of the
    person's name ('Afabilidade Ana.csv' for the column 'Ana Souza')."""
    trait = path.stem
    for part in human.split():
        trait = trait.replace(part, "")
    return " ".join(trait.split())


def load_scores(folder: Path, human: str) -> pd.DataFrame:
    """Return a respondents x traits table of mean facet scores."""
    files = sorted(folder.glob("*.csv"))
    if not files:
        raise SystemExit(f"No .csv files in '{folder}'.")
    traits = {}
    for path in files:
        df = pd.read_csv(path, encoding="utf-8-sig")
        df.columns = [str(c).strip() for c in df.columns]
        df = df.set_index(df.columns[0])
        trait = trait_from_filename(path, human)
        traits[TRAITS_EN.get(trait, trait)] = df.apply(pd.to_numeric, errors="coerce").mean()
    table = pd.DataFrame(traits)
    if human not in table.index:
        raise SystemExit(f"Column '{human}' not found. Respondents in the files: {list(table.index)}")
    columns = [t for t in TRAIT_ORDER if t in table.columns] + [t for t in table.columns if t not in TRAIT_ORDER]
    return table[columns]


def distances(table: pd.DataFrame, human: str) -> tuple[pd.DataFrame, pd.Series]:
    others = table.drop(index=human)
    gaps = (others - table.loc[human]).abs()
    return gaps, np.sqrt((gaps ** 2).sum(axis=1))


def write_report(table, gaps, euclidean, human_label, path: Path) -> None:
    lines = [
        "Big Five comparison",
        "===================",
        "",
        "Mean facet score per trait:",
        table.round(2).to_string(),
        "",
        f"Absolute gap to {human_label} per trait:",
        gaps.round(2).to_string(),
        "",
        f"Euclidean distance to {human_label} over all traits (lower = more similar):",
        euclidean.round(2).to_string(),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _style(ax, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK_SECONDARY, length=0, labelsize=10)
    ax.set_ylabel(ylabel, color=INK_SECONDARY, fontsize=10)


def grouped_bars(table: pd.DataFrame, colors: dict, title: str, ylabel: str, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    n = len(table.index)
    width = 0.8 / n
    x = np.arange(len(table.columns))
    for i, respondent in enumerate(table.index):
        ax.bar(x + (i - (n - 1) / 2) * width, table.loc[respondent], width,
               color=colors[respondent], edgecolor=SURFACE, linewidth=2, label=respondent)
    ax.set_xticks(x, table.columns)
    _style(ax, ylabel)
    ax.set_title(title, color=INK, fontsize=13, loc="left", pad=28)
    ax.legend(frameon=False, ncols=n, loc="lower left", bbox_to_anchor=(0, 1.0),
              labelcolor=INK_SECONDARY, fontsize=10, handlelength=1, handleheight=1)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def distance_bars(euclidean: pd.Series, colors: dict, human_label: str, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    bars = ax.bar(euclidean.index, euclidean.values, 0.55,
                  color=[colors[r] for r in euclidean.index], edgecolor=SURFACE, linewidth=2)
    ax.bar_label(bars, labels=[f"{v:.2f}" for v in euclidean.values], padding=4, color=INK, fontsize=10)
    _style(ax, "Euclidean distance")
    ax.set_title(f"Overall distance to {human_label}'s personality (lower is closer)",
                 color=INK, fontsize=12, loc="left", pad=12)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scores_dir", type=Path)
    parser.add_argument("--human", required=True, help="column name of the human respondent")
    parser.add_argument("--human-label", help="name to show for the human (e.g. 'Participant A')")
    parser.add_argument("--output-dir", type=Path, default=config.EVAL_DIR / "big_five")
    args = parser.parse_args()

    table = load_scores(args.scores_dir, args.human)
    label = args.human_label or args.human
    table = table.rename(index={args.human: label})
    gaps, euclidean = distances(table, label)
    colors = dict(zip(table.index, SERIES_COLORS))

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    write_report(table, gaps, euclidean, label, out / "report.txt")
    grouped_bars(table, colors, "Big Five trait scores", "Mean facet score (4–20)", out / "1_traits.png")
    grouped_bars(gaps, colors, f"Gap to {label} per trait (lower is closer)", "Absolute difference",
                 out / "2_gap_per_trait.png")
    distance_bars(euclidean, colors, label, out / "3_overall_distance.png")
    print((out / "report.txt").read_text(encoding="utf-8"))
    print(f"Report and charts written to {out}")


if __name__ == "__main__":
    main()
