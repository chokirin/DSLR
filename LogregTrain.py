#!/usr/bin/env python3
"""
logreg_train.py
One-vs-Rest logistic regression trained with full-batch gradient descent.
Saves weights to weights.json.
"""
 
import sys
import csv
import math
import json
import argparse
 
HOUSES = ["Gryffindor", "Hufflepuff", "Ravenclaw", "Slytherin"]
 
FEATURES = [
    "Herbology",
    "Defense Against the Dark Arts",
    "Charms",
    "Ancient Runes",
    "Transfiguration",
    "Potions",
    "Flying",
    "Divination",
    "Muggle Studies",
    "History of Magic",
    "Astronomy",
]
 
 
# ──────────────────────────────────────────────
# Math
# ──────────────────────────────────────────────
 
def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)
 
 
def dot(w, x):
    return sum(wi * xi for wi, xi in zip(w, x))
 
 
# ──────────────────────────────────────────────
# Data loading
# ──────────────────────────────────────────────
 
def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
 
 
def build_dataset(rows, features):
    """
    Returns (X, y_map, feature_means, feature_stds)
    X: list of feature vectors (with bias term prepended)
    y_map: {house: [0/1, ...]}  binary label per classifier
    """
    raw = []
    labels = []
    for row in rows:
        house = row.get("Hogwarts House", "").strip()
        if house not in HOUSES:
            continue
        vec = []
        valid = True
        for f in features:
            val = row.get(f, "").strip()
            if not val:
                valid = False
                break
            try:
                vec.append(float(val))
            except ValueError:
                valid = False
                break
        if valid:
            raw.append(vec)
            labels.append(house)
 
    n_feat = len(features)
    n = len(raw)
 
    # Compute mean / std for normalisation (from scratch)
    means = []
    stds  = []
    for j in range(n_feat):
        col = [raw[i][j] for i in range(n)]
        m   = sum(col) / n
        s   = math.sqrt(sum((v - m) ** 2 for v in col) / n)
        means.append(m)
        stds.append(s if s > 1e-9 else 1.0)
 
    # Normalise and add bias
    X = []
    for vec in raw:
        normalised = [(vec[j] - means[j]) / stds[j] for j in range(n_feat)]
        X.append([1.0] + normalised)   # bias first
 
    y_map = {h: [1.0 if lbl == h else 0.0 for lbl in labels] for h in HOUSES}
 
    return X, y_map, means, stds
 
 
# ──────────────────────────────────────────────
# Full-batch gradient descent (mandatory)
# ──────────────────────────────────────────────
 
def full_batch_gd(X, y, lr=0.1, n_iter=1000):
    """Full-batch gradient descent."""
    m = len(y)
    d = len(X[0])
    w = [0.0] * d
    for _ in range(n_iter):
        grad = [0.0] * d
        for xi, yi in zip(X, y):
            err = sigmoid(dot(w, xi)) - yi
            for k in range(d):
                grad[k] += err * xi[k]
        for k in range(d):
            w[k] -= lr * grad[k] / m
    return w
 
 
# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
 
def main():
    parser = argparse.ArgumentParser(description="Train one-vs-rest logistic regression (batch GD).")
    parser.add_argument("dataset", nargs="?", default="dataset_train.csv")
    parser.add_argument("--lr",     type=float, default=0.1,   help="Learning rate")
    parser.add_argument("--iter",   type=int,   default=1000,  help="Number of iterations")
    parser.add_argument("--output", default="weights.json")
    args = parser.parse_args()
 
    print(f"Loading '{args.dataset}'...")
    try:
        rows = load_csv(args.dataset)
    except FileNotFoundError:
        print(f"Error: '{args.dataset}' not found.")
        sys.exit(1)
 
    X, y_map, means, stds = build_dataset(rows, FEATURES)
    print(f"Training set: {len(X)} samples, {len(FEATURES)} features")
    print(f"Optimizer: full-batch GD  lr={args.lr}  iter={args.iter}")
 
    weights = {}
    for house in HOUSES:
        print(f"  Training classifier for {house}...", end=" ", flush=True)
        weights[house] = full_batch_gd(X, y_map[house], lr=args.lr, n_iter=args.iter)
        print("done")
 
    output = {
        "features": FEATURES,
        "means":    means,
        "stds":     stds,
        "weights":  weights,
    }
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nWeights saved to '{args.output}'")
 
    # Training accuracy
    labels = [
        row.get("Hogwarts House", "").strip()
        for row in rows
        if row.get("Hogwarts House", "").strip() in HOUSES
        and all(row.get(feat, "").strip() for feat in FEATURES)
    ]
    correct = sum(
        1 for xi, true_h in zip(X, labels)
        if max(HOUSES, key=lambda h: sigmoid(dot(weights[h], xi))) == true_h
    )
    print(f"Training accuracy: {correct}/{len(labels)} = {correct / len(labels) * 100:.2f}%")
 
 
if __name__ == "__main__":
    main()
 

