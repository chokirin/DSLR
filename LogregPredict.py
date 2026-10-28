#!/usr/bin/env python3
"""
logreg_predict.py
Load weights.json produced by logreg_train.py, predict houses for dataset_test.csv,
and write houses.csv.
"""
 
import sys
import csv
import math
import json
import argparse
 
HOUSES = ["Gryffindor", "Hufflepuff", "Ravenclaw", "Slytherin"]
 
 
def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)
 
 
def dot(w, x):
    return sum(wi * xi for wi, xi in zip(w, x))
 
 
def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
 
 
def load_weights(path):
    with open(path) as f:
        return json.load(f)
 
 
def predict(rows, model):
    features = model["features"]
    means    = model["means"]
    stds     = model["stds"]
    weights  = model["weights"]
 
    results = []
    for idx, row in enumerate(rows):
        # Build feature vector; use 0 for missing values (mean-imputation after normalisation)
        vec = []
        for j, f in enumerate(features):
            val = row.get(f, "").strip()
            try:
                norm = (float(val) - means[j]) / stds[j]
            except (ValueError, ZeroDivisionError):
                norm = 0.0          # impute with normalised mean
            vec.append(norm)
 
        x = [1.0] + vec            # prepend bias
 
        scores = {h: sigmoid(dot(weights[h], x)) for h in HOUSES}
        pred   = max(scores, key=scores.get)
        results.append((idx, pred))
 
    return results
 
 
def write_predictions(results, output_path):
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Index", "Hogwarts House"])
        for idx, house in results:
            writer.writerow([idx, house])
    print(f"Predictions written to '{output_path}'")
 
 
def main():
    parser = argparse.ArgumentParser(description="Predict Hogwarts houses.")
    parser.add_argument("dataset", nargs="?", default="dataset_test.csv")
    parser.add_argument("weights", nargs="?", default="weights.json")
    parser.add_argument("--output", default="houses.csv")
    args = parser.parse_args()
 
    try:
        rows = load_csv(args.dataset)
    except FileNotFoundError:
        print(f"Error: dataset '{args.dataset}' not found.")
        sys.exit(1)
 
    try:
        model = load_weights(args.weights)
    except FileNotFoundError:
        print(f"Error: weights file '{args.weights}' not found. Run logreg_train.py first.")
        sys.exit(1)
 
    print(f"Predicting {len(rows)} students...")
    results = predict(rows, model)
    write_predictions(results, args.output)
 
    # Distribution summary
    from collections import Counter
    dist = Counter(h for _, h in results)
    print("\nPredicted distribution:")
    for h in HOUSES:
        print(f"  {h:<15}: {dist.get(h, 0):>4}")
 
 
if __name__ == "__main__":
    main()
 