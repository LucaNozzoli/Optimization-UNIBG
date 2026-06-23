# Breast Cancer Classification through the Lens of Optimization

Final project for the **Optimization** course. The goal is to treat a binary classification task as an
**optimization problem** and solve it with the different algorithms studied in class, then compare them.

## Dataset

[Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) —
569 samples, 30 numerical features, binary label (malignant / benign). Loaded directly via
`sklearn.datasets.load_breast_cancer` (no download needed).

## What the notebook does

- **Part A — Classification as smooth convex optimization.** L2-regularized logistic regression,
  minimized from scratch by **Gradient Descent**, **Stochastic Gradient Descent** and **Newton's
  method**, with step sizes derived from the smoothness `L` and strong-convexity `μ` constants.
  Convergence of `f(wₜ) − f*` is compared across the three algorithms.
- **Part B — Classification by SVM.** Soft-margin SVM solved in **primal** and **dual** form with
  `cvxpy`, support vectors recovered from the KKT conditions, and **polynomial kernels** + the effect
  of the penalty `C`.
- **Baseline.** A CART decision tree, with a discussion of the Optimal Classification Tree (MILP).
- A final **comparison table** of test accuracy across all methods.

## Repository structure

```
.
├── Breast_Cancer_Optimization_Project.ipynb   # main analysis notebook
└── README.md
```

## Requirements

- Python 3.9+
- `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `cvxpy`

Install with:

```bash
pip install numpy pandas matplotlib scikit-learn cvxpy
```

## How to run

```bash
jupyter notebook Breast_Cancer_Optimization_Project.ipynb
```

Then run the cells top to bottom. The notebook is self-contained: it loads the data, trains every
model and produces all figures and tables.

