#!/usr/bin/env python3
"""
pair_plot.py
Scatter plot matrix for all numeric features in the Hogwarts dataset.
Diagonal: KDE-like histogram per house.
Off-diagonal: scatter coloured by house.
"""
 
import sys
import csv
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
 
HOUSES = ["Gryffindor", "Hufflepuff", "Ravenclaw", "Slytherin"]
HOUSE_COLORS = {
    "Gryffindor": "#ae0001",
    "Hufflepuff": "#ecb939",
    "Ravenclaw":  "#4169e1",
    "Slytherin":  "#2a623d",
}
 
COURSES = [
    "Arithmancy", "Astronomy", "Herbology",
    "Defense Against the Dark Arts", "Divination", "Muggle Studies",
    "Ancient Runes", "History of Magic", "Transfiguration",
    "Potions", "Care of Magical Creatures", "Charms", "Flying",
]
 
SHORT = {
    "Arithmancy": "Arith", "Astronomy": "Astro", "Herbology": "Herb",
    "Defense Against the Dark Arts": "DADA", "Divination": "Divin",
    "Muggle Studies": "Muggle", "Ancient Runes": "Runes",
    "History of Magic": "HoM", "Transfiguration": "Transf",
    "Potions": "Potions", "Care of Magical Creatures": "CoMC",
    "Charms": "Charms", "Flying": "Flying",
}
 
 
def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
 
 
def build_vectors(rows, courses):
    """Returns {course: {house: [float, ...]}}."""
    data = {c: {h: [] for h in HOUSES} for c in courses}
    for row in rows:
        house = row.get("Hogwarts House", "").strip()
        if house not in HOUSES:
            continue
        for c in courses:
            val = row.get(c, "").strip()
            if val:
                try:
                    data[c][house].append(float(val))
                except ValueError:
                    pass
    return data
 
 
def simple_hist(ax, values, color, bins=20):
    if not values:
        return
    lo = min(values)
    hi = max(values)
    if lo == hi:
        ax.bar([lo], [len(values)], color=color, alpha=0.6, width=0.5)
        return
    w = (hi - lo) / bins
    counts = [0] * bins
    for v in values:
        b = min(int((v - lo) / w), bins - 1)
        counts[b] += 1
    xs = [lo + (i + 0.5) * w for i in range(bins)]
    ax.bar(xs, counts, width=w * 0.85, color=color, alpha=0.55, edgecolor="none")
 
 
def plot_pair(data, courses, output="pair_plot.png"):
    n = len(courses)
    fig, axes = plt.subplots(n, n, figsize=(2.5 * n, 2.5 * n))
    fig.patch.set_facecolor("#0d1117")
    fig.suptitle(
        "Pair Plot – Hogwarts Score Features",
        color="white", fontsize=16, fontweight="bold", y=1.002
    )
 
    for i, ci in enumerate(courses):
        for j, cj in enumerate(courses):
            ax = axes[i][j]
            ax.set_facecolor("#161b22")
            for spine in ax.spines.values():
                spine.set_color("#30363d")
                spine.set_linewidth(0.4)
            ax.tick_params(labelsize=5, colors="#8b949e", length=2)
 
            if i == j:
                # Diagonal: histogram per house
                for h in HOUSES:
                    simple_hist(ax, data[ci][h], HOUSE_COLORS[h])
            else:
                # Off-diagonal: scatter
                for h in HOUSES:
                    xs = data[cj][h]
                    ys = data[ci][h]
                    # Pair only rows present in both – zip by position (same house, same order)
                    size = min(len(xs), len(ys))
                    if size:
                        ax.scatter(xs[:size], ys[:size],
                                   c=HOUSE_COLORS[h], alpha=0.3, s=2,
                                   edgecolors="none")
 
            # Labels only on edges
            if i == n - 1:
                ax.set_xlabel(SHORT[cj], color="#c9d1d9", fontsize=7)
            if j == 0:
                ax.set_ylabel(SHORT[ci], color="#c9d1d9", fontsize=7, rotation=90)
            ax.set_xticks([])
            ax.set_yticks([])
 
    patches = [mpatches.Patch(color=HOUSE_COLORS[h], label=h) for h in HOUSES]
    fig.legend(handles=patches, loc="upper right",
               facecolor="#161b22", edgecolor="#30363d",
               labelcolor="white", fontsize=9, framealpha=0.9,
               bbox_to_anchor=(1.0, 1.0))
 
    plt.tight_layout(rect=[0, 0, 0.97, 0.99])
    plt.savefig(output, dpi=130, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Saved → {output}")
    print(
        "\nFor logistic regression, drop features that are highly correlated\n"
        "(e.g. Astronomy ↔ DADA) and those with near-zero variance across houses\n"
        "(e.g. Arithmancy, Care of Magical Creatures).\n"
        "Good discriminating features: Herbology, DADA, Charms, Ancient Runes,\n"
        "Transfiguration, Potions, Flying."
    )
 
 
def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "dataset_train.csv"
    try:
        rows = load_csv(path)
    except FileNotFoundError:
        print(f"File '{path}' not found.")
        sys.exit(1)
 
    data = build_vectors(rows, COURSES)
    plot_pair(data, COURSES)
 
 
if __name__ == "__main__":
    main()
 
