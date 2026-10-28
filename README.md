# DSLR – Hogwarts Sorting Hat

A machine-learning project: data exploration + one-vs-rest logistic regression
to sort Hogwarts students into their houses.

## Files

| Script | Purpose |
|---|---|
| `describe.py` | Statistical summary (no stdlib stats functions) |
| `histogram.py` | Which course is homogeneous across houses? |
| `scatter_plot.py` | Which two features are most similar? |
| `pair_plot.py` | Full scatter-plot matrix |
| `logreg_train.py` | Train OvR logistic regression → `weights.json` |
| `logreg_predict.py` | Predict → `houses.csv` |

## Quick Start

```bash
# 1. Describe the dataset
python Describe.py dataset_train.csv

# 2. Visualise
python Histogram.py   dataset_train.csv
python Scatterplot.py dataset_train.csv
python Pairplot.py   dataset_train.csv

# 3. Train (default: full-batch GD)
python LogregTrain.py dataset_train.csv

# 3b. Train with stochastic GD (bonus)
python LogregTrainBonus.py dataset_train.csv --optimizer sgd --lr 0.05 --iter 2000

# 3c. Train with mini-batch GD (bonus)
python LogregTrainBonus.py dataset_train.csv --optimizer mini-batch --batch-size 64

# 4. Predict
python LogregPredict.py dataset_test.csv weights.json
```

## Design Choices

### describe.py
All statistics (count, mean, std, min, 25 %, 50 %, 75 %, max, variance,
skewness, kurtosis, range, IQR) are implemented from first principles using
only Python builtins — no numpy, pandas, scipy, or stdlib `statistics`.

Percentiles use linear interpolation on a hand-rolled insertion sort.

### Logistic Regression
- **Model**: one logistic classifier per house (one-vs-rest / OvA).
- **Optimisers**: full-batch GD (mandatory), SGD, mini-batch GD (bonus).
- **Features**: 11 courses selected after pair-plot analysis; highly correlated
  pairs (Astronomy ↔ DADA) are reduced to one representative.
- **Preprocessing**: z-score normalisation with mean/std computed without numpy.
- **Missing values**: imputed as the feature mean (→ 0 after normalisation).
- **Weights format**: JSON with `features`, `means`, `stds`, `weights`.

### Dependencies
Only `matplotlib` for plotting — everything else is stdlib.
```
pip install matplotlib
```
