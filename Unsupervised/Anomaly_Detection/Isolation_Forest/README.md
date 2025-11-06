# Isolation Forest Implementation

A pure Python implementation of the Isolation Forest algorithm for anomaly detection.

## Overview

Isolation Forest is an unsupervised learning algorithm for anomaly detection that works on the principle of isolating anomalies. The algorithm builds an ensemble of isolation trees for a given dataset, and anomalies are those instances that have shorter average path lengths in the trees.

### How It Works

1. **Random Partitioning**: The algorithm recursively partitions data by randomly selecting a feature and a split value
2. **Isolation Trees**: Multiple trees are built on random subsamples of the data
3. **Path Length**: Anomalies are easier to isolate (fewer partitions needed), resulting in shorter path lengths
4. **Anomaly Score**: The final anomaly score is based on the average path length across all trees

## Features

- Pure NumPy implementation (no sklearn dependency)
- Compatible with scikit-learn API conventions
- Efficient random subsampling
- Configurable ensemble size and contamination
- Methods for scoring, prediction, and decision functions

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd machine-learning

# Install dependencies
pip install numpy matplotlib
```

## Usage

### Basic Example

```python
import numpy as np
from isolation_forest import IsolationForest

# Generate sample data
X = np.random.randn(100, 2)
X = np.vstack([X, np.random.uniform(-5, 5, (10, 2))])  # Add outliers

# Create and fit the model
iso_forest = IsolationForest(
    n_estimators=100,
    max_samples=256,
    contamination=0.1,
    random_state=42
)
iso_forest.fit(X)

# Predict anomalies
predictions = iso_forest.predict(X)
# Returns: 1 for inliers, -1 for outliers

# Get anomaly scores
scores = iso_forest.score_samples(X)
# Lower scores indicate anomalies
```

### Running Examples

```bash
python example_usage.py
```

This will run several examples demonstrating:
- Basic usage and accuracy measurement
- Visualization of results
- Parameter tuning effects
- Multi-dimensional data handling

## API Reference

### IsolationForest

**Parameters:**

- `n_estimators` (int, default=100): Number of isolation trees in the ensemble
- `max_samples` (int or float, default=256): Number of samples to draw for training each tree
  - If int: draw exactly `max_samples` samples
  - If float: draw `max_samples * n_samples` samples
- `contamination` (float, default=0.1): Expected proportion of outliers in the dataset (used for threshold)
- `max_features` (int, optional): Number of features to consider for each tree (default: all features)
- `random_state` (int, optional): Random seed for reproducibility

**Methods:**

- `fit(X, y=None)`: Fit the Isolation Forest model
  - `X`: array-like of shape (n_samples, n_features)
  - Returns: self

- `predict(X)`: Predict if samples are outliers or not
  - `X`: array-like of shape (n_samples, n_features)
  - Returns: array of shape (n_samples,) with values 1 (inlier) or -1 (outlier)

- `score_samples(X)`: Calculate anomaly scores for samples
  - `X`: array-like of shape (n_samples, n_features)
  - Returns: array of anomaly scores (lower = more anomalous)

- `decision_function(X)`: Calculate decision function values
  - `X`: array-like of shape (n_samples, n_features)
  - Returns: array where higher values indicate anomalies

- `fit_predict(X, y=None)`: Fit model and predict on the same data
  - Convenience method combining fit() and predict()

## Algorithm Details

### Isolation Tree Construction

Each tree is built by:
1. Randomly selecting a feature
2. Randomly selecting a split value between min and max of that feature
3. Recursively partitioning data until:
   - Maximum height is reached
   - Node contains only one sample
   - All samples in node are identical

### Anomaly Score

The anomaly score is calculated as:

```
score(x) = 2^(-E(h(x)) / c(n))
```

Where:
- `E(h(x))` is the average path length of sample x across all trees
- `c(n)` is the average path length of unsuccessful search in a Binary Search Tree
- Scores close to 1 indicate anomalies
- Scores much smaller than 0.5 indicate normal instances

### Time Complexity

- Training: O(t * ψ * log(ψ))
  - t = number of trees
  - ψ = subsample size
- Prediction: O(t * log(ψ)) per sample

## Parameters Guide

### n_estimators
- More trees = more stable predictions but slower
- Typical range: 50-200
- Default of 100 works well for most cases

### max_samples
- Smaller values = faster training, may miss patterns
- Larger values = better pattern detection, slower
- Default of 256 is recommended in original paper
- Use "auto" for large datasets

### contamination
- Should match expected proportion of outliers
- Too low = miss some anomalies
- Too high = many false positives
- Typical range: 0.05-0.15

## Comparison with Scikit-learn

This implementation follows scikit-learn's API and should produce similar results to `sklearn.ensemble.IsolationForest`. Key differences:
- Pure NumPy implementation (educational/transparent)
- Slightly different random partitioning strategy
- No warm_start or other advanced features

## References

### Original Research Paper

**Isolation Forest** (2008) - The foundational paper introducing the algorithm:
- **Authors**: Fei Tony Liu, Kai Ming Ting, Zhi-Hua Zhou
- **Conference**: 2008 Eighth IEEE International Conference on Data Mining (ICDM)
- **Pages**: 413-422
- **DOI**: [10.1109/ICDM.2008.17](https://doi.org/10.1109/ICDM.2008.17)
- **PDF**: Available locally as [`isolation_forest_paper_2008.pdf`](./isolation_forest_paper_2008.pdf)
- **Online Sources**:
  - [Nanjing University (Free PDF)](https://cs.nju.edu.cn/zhouzh/zhouzh.files/publication/icdm08b.pdf)
  - [IEEE Xplore](https://ieeexplore.ieee.org/document/4781136/)
  - [Semantic Scholar](https://www.semanticscholar.org/paper/Isolation-Forest-Liu-Ting/00a1077d298f2917d764eb729ab1bc86af3bd241)
  - [ResearchGate](https://www.researchgate.net/publication/224384174_Isolation_Forest)

### Extended Work

- Liu, F. T., Ting, K. M., & Zhou, Z. H. (2012). "Isolation-based anomaly detection." ACM Transactions on Knowledge Discovery from Data (TKDD), 6(1), 3.
  - [ACM Digital Library](https://dl.acm.org/doi/10.1145/2133360.2133363)

## License

MIT License

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
