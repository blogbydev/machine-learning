"""
Isolation Forest Implementation

An anomaly detection algorithm that isolates observations by randomly selecting
a feature and then randomly selecting a split value between the maximum and
minimum values of the selected feature.

Anomalies are more susceptible to isolation and hence have shorter path lengths.
"""

import numpy as np
from typing import Optional, Union


class IsolationTree:
    """
    Single Isolation Tree for the Isolation Forest.

    Attributes:
        height_limit: Maximum height of the tree
        n_nodes: Number of nodes in the tree
        split_feature: Feature index used for splitting at this node
        split_value: Value used for splitting at this node
        left: Left child node
        right: Right child node
        size: Number of samples in this node
    """

    def __init__(self, height_limit: int):
        self.height_limit = height_limit
        self.n_nodes = 0
        self.split_feature = None
        self.split_value = None
        self.left = None
        self.right = None
        self.size = 0

    def fit(self, X: np.ndarray, current_height: int = 0):
        """
        Build the isolation tree.

        Args:
            X: Training data of shape (n_samples, n_features)
            current_height: Current depth in the tree
        """
        self.size = X.shape[0]

        # Stop conditions: reached height limit or all samples are identical
        if current_height >= self.height_limit or X.shape[0] <= 1:
            return

        # Check if all values are the same
        if np.all(X == X[0]):
            return

        # Randomly select a feature
        n_features = X.shape[1]
        self.split_feature = np.random.randint(0, n_features)

        # Get min and max values for the selected feature
        feature_values = X[:, self.split_feature]
        min_val = feature_values.min()
        max_val = feature_values.max()

        # If all values in this feature are the same, don't split
        if min_val == max_val:
            return

        # Randomly select a split value
        self.split_value = np.random.uniform(min_val, max_val)

        # Split the data
        left_mask = feature_values < self.split_value
        X_left = X[left_mask]
        X_right = X[~left_mask]

        # Recursively build left and right subtrees
        if X_left.shape[0] > 0:
            self.left = IsolationTree(self.height_limit)
            self.left.fit(X_left, current_height + 1)

        if X_right.shape[0] > 0:
            self.right = IsolationTree(self.height_limit)
            self.right.fit(X_right, current_height + 1)

    def path_length(self, x: np.ndarray, current_height: int = 0) -> float:
        """
        Calculate the path length for a single sample.

        Args:
            x: Single sample of shape (n_features,)
            current_height: Current depth in the tree

        Returns:
            Path length for the sample
        """
        # External node (leaf)
        if self.split_feature is None:
            # Adjust for unseen samples using average path length
            return current_height + self._c(self.size)

        # Internal node - traverse to appropriate child
        if x[self.split_feature] < self.split_value:
            if self.left is not None:
                return self.left.path_length(x, current_height + 1)
            else:
                return current_height + 1
        else:
            if self.right is not None:
                return self.right.path_length(x, current_height + 1)
            else:
                return current_height + 1

    @staticmethod
    def _c(n: int) -> float:
        """
        Average path length of unsuccessful search in Binary Search Tree.

        Args:
            n: Number of data points

        Returns:
            Average path length
        """
        if n <= 1:
            return 0
        return 2 * (np.log(n - 1) + 0.5772156649) - (2 * (n - 1) / n)


class IsolationForest:
    """
    Isolation Forest for anomaly detection.

    The algorithm isolates observations by randomly selecting a feature and then
    randomly selecting a split value between the maximum and minimum values of
    the selected feature. Anomalies are more susceptible to isolation and hence
    have shorter path lengths in the trees.

    Parameters:
        n_estimators: Number of isolation trees to build
        max_samples: Number of samples to draw for training each tree
                    If int, draw max_samples samples
                    If float, draw max_samples * n_samples samples
        contamination: Expected proportion of outliers in the dataset
        max_features: Number of features to consider for each tree (default: all)
        random_state: Random seed for reproducibility

    Attributes:
        trees: List of fitted isolation trees
        score_threshold: Threshold for anomaly classification
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_samples: Union[int, float] = 256,
        contamination: float = 0.1,
        max_features: Optional[int] = None,
        random_state: Optional[int] = None
    ):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.contamination = contamination
        self.max_features = max_features
        self.random_state = random_state
        self.trees = []
        self.score_threshold = None

        if random_state is not None:
            np.random.seed(random_state)

    def fit(self, X: np.ndarray, y=None):
        """
        Fit the Isolation Forest model.

        Args:
            X: Training data of shape (n_samples, n_features)
            y: Ignored, present for API consistency

        Returns:
            self: Fitted estimator
        """
        n_samples, n_features = X.shape

        # Determine number of samples per tree
        if isinstance(self.max_samples, float):
            n_samples_tree = int(self.max_samples * n_samples)
        else:
            n_samples_tree = min(self.max_samples, n_samples)

        # Calculate height limit for trees
        height_limit = int(np.ceil(np.log2(n_samples_tree)))

        # Build the forest
        self.trees = []
        for _ in range(self.n_estimators):
            # Sample data for this tree
            sample_indices = np.random.choice(
                n_samples,
                size=n_samples_tree,
                replace=False
            )
            X_sample = X[sample_indices]

            # Optionally sample features
            if self.max_features is not None:
                feature_indices = np.random.choice(
                    n_features,
                    size=min(self.max_features, n_features),
                    replace=False
                )
                X_sample = X_sample[:, feature_indices]

            # Build tree
            tree = IsolationTree(height_limit)
            tree.fit(X_sample)
            self.trees.append(tree)

        # Calculate threshold based on contamination
        scores = self.score_samples(X)
        self.score_threshold = np.percentile(scores, (1 - self.contamination) * 100)

        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """
        Calculate anomaly scores for samples.

        Lower scores indicate anomalies (easier to isolate).

        Args:
            X: Data of shape (n_samples, n_features)

        Returns:
            Anomaly scores for each sample
        """
        n_samples = X.shape[0]
        avg_path_lengths = np.zeros(n_samples)

        # Calculate average path length across all trees
        for tree in self.trees:
            for i in range(n_samples):
                avg_path_lengths[i] += tree.path_length(X[i])

        avg_path_lengths /= len(self.trees)

        # Normalize by expected path length
        # c_n is the average path length of unsuccessful search in BST
        c_n = IsolationTree._c(self.max_samples if isinstance(self.max_samples, int)
                               else int(self.max_samples * n_samples))

        # Anomaly score: 2^(-E(h(x))/c(n))
        # Values close to 1 indicate anomalies
        # Values much smaller than 0.5 indicate normal instances
        scores = np.power(2, -avg_path_lengths / c_n)

        return scores

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict if samples are anomalies or not.

        Args:
            X: Data of shape (n_samples, n_features)

        Returns:
            Array of predictions: 1 for inliers, -1 for outliers
        """
        scores = self.score_samples(X)
        predictions = np.where(scores > self.score_threshold, -1, 1)
        return predictions

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """
        Calculate decision function (opposite of score_samples for sklearn compatibility).

        Higher values indicate anomalies.

        Args:
            X: Data of shape (n_samples, n_features)

        Returns:
            Decision function values
        """
        scores = self.score_samples(X)
        # Invert so that higher values indicate anomalies
        return -scores

    def fit_predict(self, X: np.ndarray, y=None) -> np.ndarray:
        """
        Fit the model and predict on the same data.

        Args:
            X: Training data of shape (n_samples, n_features)
            y: Ignored, present for API consistency

        Returns:
            Array of predictions: 1 for inliers, -1 for outliers
        """
        self.fit(X, y)
        return self.predict(X)
