#!/usr/bin/env python3
"""
scatter_plot.py
What are the two features that are similar?
→ Astronomy vs Defense Against the Dark Arts (strong negative/positive linear correlation)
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
    "Ravenclaw":  "#222f5b",
    "Slytherin":  "#2a623d",
}
 
COURSES = [
    "Arithmancy", "Astronomy", "Herbology",
    "Defense Against the Dark Arts", "Divination", "Muggle Studies",
    "Ancient Runes", "History of Magic", "Transfiguration",
    "Potions", "Care of Magical Creatures", "Charms", "Flying",
]
 
 
def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
 
 
def correlation(xs, ys):
    """Pearson r – computed from scratch."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num  = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den  = math.sqrt(sum((x - mx) ** 2 for x in xs) *
                     sum((y - my) ** 2 for y in ys))
    return num / den if den else 0.0
 
 
def find_most_similar(rows):
    """Find the pair of courses with the highest |correlation|."""
    # Build column vectors (only rows with both values)
    best_r  = -1
    best_pair = (None, None)
 
    for i, c1 in enumerate(COURSES):
        for c2 in COURSES[i+1:]:
            xs, ys = [], []
            for row in rows:
                v1 = row.get(c1, "").strip()
                v2 = row.get(c2, "").strip()
                if v1 and v2:
                    try:
                        xs.append(float(v1))
                        ys.append(float(v2))
                    except ValueError:
                        pass
            if len(xs) < 10:
                continue
            r = abs(correlation(xs, ys))
            if r > best_r:
                best_r = r
                best_pair = (c1, c2)
 
    return best_pair, best_r
 
 
def plot_scatter(rows, c1, c2, r, output="scatter_plot.png"):
    house_data = {h: ([], []) for h in HOUSES}
    for row in rows:
        h  = row.get("Hogwarts House", "").strip()
        v1 = row.get(c1, "").strip()
        v2 = row.get(c2, "").strip()
        if h in HOUSES and v1 and v2:
            try:
                house_data[h][0].append(float(v1))
                house_data[h][1].append(float(v2))
            except ValueError:
                pass
 
    fig, ax = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#161b22")
 
    for spine in ax.spines.values():
        spine.set_color("#30363d")
 
    for h in HOUSES:
        xs, ys = house_data[h]
        ax.scatter(xs, ys, c=HOUSE_COLORS[h], alpha=0.55, s=25,
                   edgecolors="none", label=h)
 
    ax.set_xlabel(c1, color="#c9d1d9", fontsize=12)
    ax.set_ylabel(c2, color="#c9d1d9", fontsize=12)
    ax.tick_params(colors="#8b949e")
    ax.set_title(
        f"Most Similar Features\n{c1}  vs  {c2}\n|Pearson r| = {r:.4f}",
        color="white", fontsize=13, fontweight="bold"
    )
 
    patches = [mpatches.Patch(color=HOUSE_COLORS[h], label=h) for h in HOUSES]
    ax.legend(handles=patches, facecolor="#161b22", edgecolor="#30363d",
              labelcolor="white", fontsize=10)
 
    # Annotation box
    ax.text(0.02, 0.97,
            "These two courses share a nearly\nperfect linear relationship,\n"
            "making one redundant for training.",
            transform=ax.transAxes, va="top", ha="left",
            color="#ffd700", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#21262d",
                      edgecolor="#ffd700", alpha=0.85))
 
    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Saved → {output}")
    print(f"\nAnswer: '{c1}' and '{c2}' are the two most similar features (|r| = {r:.4f}).")
 
 
def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "dataset_train.csv"
    try:
        rows = load_csv(path)
    except FileNotFoundError:
        print(f"File '{path}' not found.")
        sys.exit(1)
 
    (c1, c2), r = find_most_similar(rows)
    plot_scatter(rows, c1, c2, r)
 
 
if __name__ == "__main__":
    main()
 