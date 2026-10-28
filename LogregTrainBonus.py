#!/usr/bin/env python3
"""
logreg_train_bonus.py  (Bonus Part)
One-vs-Rest logistic regression with stochastic and mini-batch gradient descent.
Saves weights to weights.json (same format as logreg_train.py).
 
Usage:
    # Stochastic GD (one sample per update)
    python logreg_train_bonus.py dataset_train.csv --optimizer sgd
 
    # Mini-batch GD
    python logreg_train_bonus.py dataset_train.csv --optimizer mini-batch --batch-size 64
"""
 
import sys
import csv
import math
import json
import random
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
# Data loading  (shared with logreg_train.py)
# ──────────────────────────────────────────────
 
def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
 
 
def build_dataset(rows, features):
    raw, labels = [], []
    for row in rows:
        house = row.get("Hogwarts House", "").strip()
        if house not in HOUSES:
            continue
        vec, valid = [], True
        for f in features:
            val = row.get(f, "").strip()
            if not val:
                valid = False; break
            try:
                vec.append(float(val))
            except ValueError:
                valid = False; break
        if valid:
            raw.append(vec)
            labels.append(house)
 
    n_feat, n = len(features), len(raw)
    means, stds = [], []
    for j in range(n_feat):
        col = [raw[i][j] for i in range(n)]
        m   = sum(col) / n
        s   = math.sqrt(sum((v - m) ** 2 for v in col) / n)
        means.append(m)
        stds.append(s if s > 1e-9 else 1.0)
 
    X = [[1.0] + [(vec[j] - means[j]) / stds[j] for j in range(n_feat)]
         for vec in raw]
    y_map = {h: [1.0 if lbl == h else 0.0 for lbl in labels] for h in HOUSES}
    return X, y_map, means, stds
 
 
# ──────────────────────────────────────────────
# Bonus optimizers
# ──────────────────────────────────────────────
 
def sgd(X, y, lr=0.05, n_iter=2000):
    """
    Stochastic Gradient Descent – one weight update per training sample.
    The dataset is shuffled at the start of each epoch for better convergence.
    """
    d    = len(X[0])
    w    = [0.0] * d
    data = list(zip(X, y))
    for epoch in range(n_iter):
        random.shuffle(data)
        for xi, yi in data:
            err = sigmoid(dot(w, xi)) - yi
            for k in range(d):
                w[k] -= lr * err * xi[k]
    return w
 
 
def mini_batch_gd(X, y, lr=0.1, n_iter=1000, batch_size=32):
    """
    Mini-Batch Gradient Descent – averages the gradient over a small random
    subset of samples before each weight update.
    Balances the stability of batch GD with the speed of SGD.
    """
    m    = len(y)
    d    = len(X[0])
    w    = [0.0] * d
    data = list(zip(X, y))
    for _ in range(n_iter):
        random.shuffle(data)
        for start in range(0, m, batch_size):
            batch = data[start:start + batch_size]
            bsz   = len(batch)
            grad  = [0.0] * d
            for xi, yi in batch:
                err = sigmoid(dot(w, xi)) - yi
                for k in range(d):
                    grad[k] += err * xi[k]
            for k in range(d):
                w[k] -= lr * grad[k] / bsz
    return w
 
 
OPTIMIZERS = {
    "sgd":        sgd,
    "mini-batch": mini_batch_gd,
}
 
 
# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
 
def main():
    parser = argparse.ArgumentParser(
        description="Train one-vs-rest logistic regression (bonus optimizers)."
    )
    parser.add_argument("dataset",     nargs="?",  default="dataset_train.csv")
    parser.add_argument("--optimizer", choices=["sgd", "mini-batch"], default="sgd",
                        help="sgd = stochastic GD | mini-batch = mini-batch GD")
    parser.add_argument("--lr",        type=float, default=0.05,  help="Learning rate")
    parser.add_argument("--iter",      type=int,   default=2000,  help="Number of epochs/iterations")
    parser.add_argument("--batch-size",type=int,   default=32,    help="Batch size (mini-batch only)")
    parser.add_argument("--output",    default="weights.json")
    args = parser.parse_args()
 
    print(f"Loading '{args.dataset}'...")
    try:
        rows = load_csv(args.dataset)
    except FileNotFoundError:
        print(f"Error: '{args.dataset}' not found.")
        sys.exit(1)
 
    X, y_map, means, stds = build_dataset(rows, FEATURES)
    print(f"Training set: {len(X)} samples, {len(FEATURES)} features")
 
    opt_label = args.optimizer
    if args.optimizer == "mini-batch":
        opt_label += f" (batch_size={args.batch_size})"
    print(f"Optimizer: {opt_label}  lr={args.lr}  iter={args.iter}")
 
    weights = {}
    for house in HOUSES:
        print(f"  Training classifier for {house}...", end=" ", flush=True)
        if args.optimizer == "mini-batch":
            w = mini_batch_gd(X, y_map[house], lr=args.lr, n_iter=args.iter,
                               batch_size=args.batch_size)
        else:
            w = sgd(X, y_map[house], lr=args.lr, n_iter=args.iter)
        weights[house] = w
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
 