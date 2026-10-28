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
 
def batch_gd(X, y, lr=0.1, n_iter=1000):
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
 
def predict_labels(X, weights):
    return [
        max(HOUSES, key=lambda h: sigmoid(dot(weights[h], xi)))
        for xi in X
    ]
 
 
def accuracy(predictions, labels):
    correct = sum(p == t for p, t in zip(predictions, labels))
    return correct, len(labels)
 
 
def confusion_matrix(predictions, labels):
    matrix = {t: {p: 0 for p in HOUSES} for t in HOUSES}
    for true_h, pred_h in zip(labels, predictions):
        matrix[true_h][pred_h] += 1
    return matrix
 
 
def print_confusion_matrix(matrix):
    print("\nConfusion Matrix:")
    header = f"{'':>15}" + "".join(f"{h:>15}" for h in HOUSES)
    print(header)
    for true_h in HOUSES:
        row = f"{true_h:>15}" + "".join(f"{matrix[true_h][p]:>15}" for p in HOUSES)
        print(row)
 
 
def main():
    parser = argparse.ArgumentParser(description="Train one-vs-rest logistic regression (batch GD).")
    parser.add_argument("dataset",    nargs="?", default="dataset_train.csv")
    parser.add_argument("--lr",       type=float, default=0.1,  help="Learning rate")
    parser.add_argument("--iter",     type=int,   default=1000, help="Number of iterations")
    parser.add_argument("--output",   default="weights.json")
    parser.add_argument("--val-split",type=float, default=0.2,
                        help="Fraction of data held out for validation (default: 0.2)")
    parser.add_argument("--no-val",   action="store_true",
                        help="Train on the full dataset without a validation split")
    args = parser.parse_args()
 
    print(f"Loading '{args.dataset}'...")
    try:
        rows = load_csv(args.dataset)
    except FileNotFoundError:
        print(f"Error: '{args.dataset}' not found.")
        sys.exit(1)
 
    # ── Split rows into train / validation ──────────────────────────
    if args.no_val:
        train_rows = rows
        val_rows   = []
    else:
        split      = int((1.0 - args.val_split) * len(rows))
        train_rows = rows[:split]
        val_rows   = rows[split:]
 
    # ── Build training dataset (means/stds computed on train only) ──
    X_train, y_map, means, stds = build_dataset(train_rows, FEATURES)
 
    n_val_label = f"  |  val: {len(val_rows)}" if val_rows else ""
    print(f"Samples — train: {len(X_train)}{n_val_label}")
    print(f"Optimizer: batch GD  lr={args.lr}  iter={args.iter}")
 
    # ── Train one classifier per house ──────────────────────────────
    weights = {}
    for house in HOUSES:
        print(f"  Training classifier for {house}...", end=" ", flush=True)
        weights[house] = batch_gd(X_train, y_map[house], lr=args.lr, n_iter=args.iter)
        print("done")
 
    # ── Save weights ─────────────────────────────────────────────────
    output = {
        "features": FEATURES,
        "means":    means,
        "stds":     stds,
        "weights":  weights,
    }
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nWeights saved to '{args.output}'")
 
    # ── Training accuracy ────────────────────────────────────────────
    train_labels = [
        row.get("Hogwarts House", "").strip()
        for row in train_rows
        if row.get("Hogwarts House", "").strip() in HOUSES
        and all(row.get(feat, "").strip() for feat in FEATURES)
    ]
    train_preds = predict_labels(X_train, weights)
    correct, total = accuracy(train_preds, train_labels)
    print(f"\nTraining   accuracy: {correct}/{total} = {correct / total * 100:.2f}%")
 
    # ── Validation accuracy (honest estimate on unseen data) ─────────
    if val_rows:
        # Normalise validation data using training means/stds
        X_val, val_labels = [], []
        for row in val_rows:
            house = row.get("Hogwarts House", "").strip()
            if house not in HOUSES:
                continue
            vec, valid = [], True
            for j, f in enumerate(FEATURES):
                val = row.get(f, "").strip()
                try:
                    vec.append((float(val) - means[j]) / stds[j])
                except (ValueError, ZeroDivisionError):
                    valid = False
                    break
            if valid:
                X_val.append([1.0] + vec)
                val_labels.append(house)
 
        val_preds = predict_labels(X_val, weights)
        correct, total = accuracy(val_preds, val_labels)
        print(f"Validation accuracy: {correct}/{total} = {correct / total * 100:.2f}%")
 
        gap = abs(
            sum(p == t for p, t in zip(train_preds, train_labels)) / len(train_labels) -
            correct / total
        ) * 100
        if gap > 5:
            print(f"⚠  Gap of {gap:.1f}% between train and val — possible overfitting.")
        else:
            print(f"✓  Train/val gap: {gap:.1f}% — model generalizes well.")
 
        print_confusion_matrix(confusion_matrix(val_preds, val_labels))
    else:
        print_confusion_matrix(confusion_matrix(train_preds, train_labels))
 
 
if __name__ == "__main__":
    main()
 
