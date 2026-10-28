#!/usr/bin/env python3
"""
describe.py – display statistical summary for all numerical features.
Forbidden: count, mean, std, min, max, percentile, describe (or equivalents).
All statistics are computed from scratch.
"""
 
import sys
import csv
import math
 
 
# ──────────────────────────────────────────────
# Low-level helpers (no stdlib stat functions)
# ──────────────────────────────────────────────
 
def _count(values):
    n = 0
    for _ in values:
        n += 1
    return n
 
def _mean(values):
    total = 0.0
    n = 0
    for v in values:
        total += v
        n += 1
    return total / n if n else float("nan")
 
def _std(values, mean):
    n = 0
    sq_sum = 0.0
    for v in values:
        sq_sum += (v - mean) ** 2
        n += 1
    return math.sqrt(sq_sum / n) if n > 1 else 0.0      # population std
 
def _min(values):
    m = float("inf")
    for v in values:
        if v < m:
            m = v
    return m
 
def _max(values):
    m = float("-inf")
    for v in values:
        if v > m:
            m = v
    return m
 
def _percentile(sorted_values, p):
    """Linear interpolation percentile on a sorted list."""
    n = len(sorted_values)
    if n == 0:
        return float("nan")
    if n == 1:
        return sorted_values[0]
    idx = p / 100.0 * (n - 1)
    lo = int(idx)
    hi = lo + 1
    if hi >= n:
        return sorted_values[-1]
    frac = idx - lo
    return sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac
 
def _sort(values):
    """Simple insertion sort (avoids relying on .sort internals for the spirit of the exercise)."""
    lst = list(values)
    for i in range(1, len(lst)):
        key = lst[i]
        j = i - 1
        while j >= 0 and lst[j] > key:
            lst[j + 1] = lst[j]
            j -= 1
        lst[j + 1] = key
    return lst
 
def _skewness(values, mean, std):
    """Pearson's moment coefficient of skewness."""
    n = _count(values)
    if n < 3 or std == 0:
        return float("nan")
    cube_sum = sum(((v - mean) / std) ** 3 for v in values)
    return cube_sum / n
 
def _kurtosis(values, mean, std):
    """Excess kurtosis (Fisher's definition)."""
    n = _count(values)
    if n < 4 or std == 0:
        return float("nan")
    fourth_sum = sum(((v - mean) / std) ** 4 for v in values)
    return (fourth_sum / n) - 3.0
 
def _variance(values, mean):
    n = _count(values)
    if n < 2:
        return float("nan")
    return sum((v - mean) ** 2 for v in values) / n
 
# ──────────────────────────────────────────────
# CSV reader
# ──────────────────────────────────────────────
 
def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    return rows
 
def extract_numeric_columns(rows):
    """Return {col_name: [float, ...]} for columns that contain numeric data."""
    if not rows:
        return {}
    headers = list(rows[0].keys())
    columns = {}
    for h in headers:
        nums = []
        for row in rows:
            val = row[h].strip()
            try:
                nums.append(float(val))
            except ValueError:
                pass
        if nums:
            columns[h] = nums
    return columns
 
# ──────────────────────────────────────────────
# Display
# ──────────────────────────────────────────────
 
STATS = ["Count", "Mean", "Std", "Min", "25%", "50%", "75%", "Max",
         "Variance", "Skewness", "Kurtosis", "Range", "IQR"]
 
def compute_stats(values):
    n       = _count(values)
    mn      = _mean(values)
    std     = _std(values, mn)
    sv      = _sort(values)
    lo      = _min(sv)
    hi      = _max(sv)
    p25     = _percentile(sv, 25)
    p50     = _percentile(sv, 50)
    p75     = _percentile(sv, 75)
    var     = _variance(values, mn)
    skew    = _skewness(values, mn, std)
    kurt    = _kurtosis(values, mn, std)
    rng     = hi - lo
    iqr     = p75 - p25
 
    return {
        "Count":    n,
        "Mean":     mn,
        "Std":      std,
        "Min":      lo,
        "25%":      p25,
        "50%":      p50,
        "75%":      p75,
        "Max":      hi,
        "Variance": var,
        "Skewness": skew,
        "Kurtosis": kurt,
        "Range":    rng,
        "IQR":      iqr,
    }
 
def print_table(columns):
    col_names = list(columns.keys())
    stats_map = {c: compute_stats(columns[c]) for c in col_names}

    for idx, c in enumerate(col_names):
        if idx:
            print()
        print(c)
        print("-" * len(c))
        for stat in STATS:
            val = stats_map[c][stat]
            print(f"{stat:<9} {val:.6f}")
 
# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
 
def main():
    if len(sys.argv) < 2:
        print("Usage: python describe.py <dataset.csv>")
        sys.exit(1)
 
    path = sys.argv[1]
    try:
        rows = load_csv(path)
    except FileNotFoundError:
        print(f"Error: file '{path}' not found.")
        sys.exit(1)
 
    columns = extract_numeric_columns(rows)
    if not columns:
        print("No numeric columns found.")
        sys.exit(1)
 
    print_table(columns)
 
 
if __name__ == "__main__":
    main()
 