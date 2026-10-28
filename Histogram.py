#!/usr/bin/env python3
"""
histogram.py
Which Hogwarts course has a homogeneous score distribution between all four houses?
"""
 
import sys
import csv
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
 
 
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
        reader = csv.DictReader(f)
        return list(reader)
 
 
def get_course_data(rows, course):
    house_scores = {h: [] for h in HOUSES}
    for row in rows:
        house = row.get("Hogwarts House", "").strip()
        val   = row.get(course, "").strip()
        if house in HOUSES and val:
            try:
                house_scores[house].append(float(val))
            except ValueError:
                pass
    return house_scores
 
 
def std_dev(values):
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
 
 
def homogeneity_score(house_scores):
    """
    Measure homogeneity across houses for a course.
    We compute the std of each house distribution's mean and std.
    Lower = more homogeneous.
    """
    means = []
    stds  = []
    for h in HOUSES:
        vals = house_scores[h]
        if not vals:
            return float("inf")
        means.append(sum(vals) / len(vals))
        stds.append(std_dev(vals))
    # How spread are the per-house means?
    grand = sum(means) / len(means)
    spread_means = math.sqrt(sum((m - grand) ** 2 for m in means) / len(means))
    return spread_means
 
 
def find_most_homogeneous(rows):
    scores = {}
    for course in COURSES:
        house_data = get_course_data(rows, course)
        # skip if any house has no data
        if any(len(v) == 0 for v in house_data.values()):
            continue
        scores[course] = (homogeneity_score(house_data), house_data)
    best = min(scores, key=lambda c: scores[c][0])
    return best, scores[best][1], scores
 
 
def plot_histogram(course, house_data, all_scores, output="histogram.png"):
    fig, axes = plt.subplots(4, 4, figsize=(18, 14))
    fig.patch.set_facecolor("#0d1117")
    fig.suptitle(
        "Hogwarts Score Distributions per House\n"
        f"Most Homogeneous: {course}",
        color="white", fontsize=15, fontweight="bold", y=0.98
    )
 
    course_list = [c for c in COURSES if c in all_scores]
    axes_flat = axes.flatten()
 
    for idx, (ax, c) in enumerate(zip(axes_flat, course_list)):
        ax.set_facecolor("#161b22")
        for spine in ax.spines.values():
            spine.set_color("#30363d")
 
        _, house_data_c = all_scores[c]
        all_vals = []
        for h in HOUSES:
            all_vals.extend(house_data_c[h])
 
        if not all_vals:
            ax.set_visible(False)
            continue
 
        lo = min(all_vals)
        hi = max(all_vals)
        bins = 20
 
        for h in HOUSES:
            vals = house_data_c[h]
            if not vals:
                continue
            width = (hi - lo) / bins if hi != lo else 1
            edges = [lo + i * width for i in range(bins + 1)]
            counts = [0] * bins
            for v in vals:
                b = int((v - lo) / width) if width else 0
                b = min(b, bins - 1)
                counts[b] += 1
            xs = [(edges[i] + edges[i+1]) / 2 for i in range(bins)]
            ax.bar(xs, counts, width=width * 0.8,
                   color=HOUSE_COLORS[h], alpha=0.55, label=h)
 
        highlight = (c == course)
        title_color = "#ffd700" if highlight else "#8b949e"
        border_color = "#ffd700" if highlight else "#30363d"
        ax.set_title(c, color=title_color, fontsize=7.5, pad=3)
        for spine in ax.spines.values():
            spine.set_color(border_color)
            spine.set_linewidth(2 if highlight else 0.5)
        ax.tick_params(colors="#8b949e", labelsize=6)
 
    # Hide unused axes
    for ax in axes_flat[len(course_list):]:
        ax.set_visible(False)
 
    # Legend
    patches = [mpatches.Patch(color=HOUSE_COLORS[h], label=h) for h in HOUSES]
    fig.legend(handles=patches, loc="lower right",
               facecolor="#161b22", edgecolor="#30363d",
               labelcolor="white", fontsize=10, framealpha=0.9)
 
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Saved → {output}")
    print(f"\nAnswer: '{course}' has the most homogeneous distribution across all four houses.")
 
 
def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "dataset_train.csv"
    try:
        rows = load_csv(path)
    except FileNotFoundError:
        print(f"File '{path}' not found.")
        sys.exit(1)
 
    course, house_data, all_scores = find_most_homogeneous(rows)
    plot_histogram(course, house_data, all_scores)
 
 
if __name__ == "__main__":
    main()
