"""
Example usage of the Isolation Forest implementation.

This script demonstrates:
1. Basic anomaly detection on synthetic data
2. Visualization of results
3. Performance evaluation
"""

import numpy as np
import matplotlib.pyplot as plt
from isolation_forest import IsolationForest


def generate_synthetic_data(n_samples=300, n_outliers=30, random_state=42):
    """
    Generate synthetic data with normal points and outliers.

    Args:
        n_samples: Number of normal samples
        n_outliers: Number of outlier samples
        random_state: Random seed

    Returns:
        X: Combined data
        y_true: True labels (1 for inliers, -1 for outliers)
    """
    np.random.seed(random_state)

    # Generate normal data (clustered)
    X_inliers = 0.3 * np.random.randn(n_samples, 2)
    X_inliers[:n_samples // 2] += [2, 2]
    X_inliers[n_samples // 2:] += [-2, -2]

    # Generate outliers (scattered)
    X_outliers = np.random.uniform(low=-6, high=6, size=(n_outliers, 2))

    # Combine data
    X = np.vstack([X_inliers, X_outliers])
    y_true = np.hstack([np.ones(n_samples), -np.ones(n_outliers)])

    # Shuffle
    shuffle_idx = np.random.permutation(len(X))
    X = X[shuffle_idx]
    y_true = y_true[shuffle_idx]

    return X, y_true


def example_basic_usage():
    """
    Basic example of Isolation Forest usage.
    """
    print("=" * 60)
    print("Example 1: Basic Usage")
    print("=" * 60)

    # Generate data
    X, y_true = generate_synthetic_data(n_samples=300, n_outliers=30)
    print(f"Generated {len(X)} samples ({np.sum(y_true == 1)} inliers, {np.sum(y_true == -1)} outliers)")

    # Create and fit Isolation Forest
    iso_forest = IsolationForest(
        n_estimators=100,
        max_samples=256,
        contamination=0.1,
        random_state=42
    )
    iso_forest.fit(X)
    print(f"Fitted Isolation Forest with {len(iso_forest.trees)} trees")

    # Predict anomalies
    y_pred = iso_forest.predict(X)
    print(f"Predictions: {np.sum(y_pred == 1)} inliers, {np.sum(y_pred == -1)} outliers")

    # Calculate accuracy
    accuracy = np.sum(y_pred == y_true) / len(y_true)
    print(f"Accuracy: {accuracy:.2%}")

    # Get anomaly scores
    scores = iso_forest.score_samples(X)
    print(f"Anomaly scores range: [{scores.min():.3f}, {scores.max():.3f}]")

    return X, y_true, y_pred, scores


def example_visualization(X, y_true, y_pred, scores):
    """
    Visualize the results.
    """
    print("\n" + "=" * 60)
    print("Example 2: Visualization")
    print("=" * 60)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Plot 1: True labels
    axes[0].scatter(X[y_true == 1, 0], X[y_true == 1, 1],
                    c='blue', s=20, label='Inliers', alpha=0.6)
    axes[0].scatter(X[y_true == -1, 0], X[y_true == -1, 1],
                    c='red', s=40, label='Outliers', alpha=0.8, marker='x')
    axes[0].set_title('True Labels')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Plot 2: Predictions
    axes[1].scatter(X[y_pred == 1, 0], X[y_pred == 1, 1],
                    c='blue', s=20, label='Predicted Inliers', alpha=0.6)
    axes[1].scatter(X[y_pred == -1, 0], X[y_pred == -1, 1],
                    c='red', s=40, label='Predicted Outliers', alpha=0.8, marker='x')
    axes[1].set_title('Predictions')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Plot 3: Anomaly scores
    scatter = axes[2].scatter(X[:, 0], X[:, 1], c=scores, s=30,
                             cmap='RdYlBu_r', alpha=0.7)
    axes[2].set_title('Anomaly Scores')
    axes[2].grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=axes[2], label='Anomaly Score')

    plt.tight_layout()
    plt.savefig('isolation_forest_results.png', dpi=150, bbox_inches='tight')
    print("Visualization saved to 'isolation_forest_results.png'")


def example_parameter_tuning():
    """
    Demonstrate the effect of different parameters.
    """
    print("\n" + "=" * 60)
    print("Example 3: Parameter Tuning")
    print("=" * 60)

    X, y_true = generate_synthetic_data(n_samples=300, n_outliers=30)

    # Test different numbers of estimators
    n_estimators_list = [10, 50, 100, 200]
    print("\nEffect of n_estimators:")
    for n_est in n_estimators_list:
        iso_forest = IsolationForest(n_estimators=n_est, random_state=42)
        iso_forest.fit(X)
        y_pred = iso_forest.predict(X)
        accuracy = np.sum(y_pred == y_true) / len(y_true)
        print(f"  n_estimators={n_est:3d}: Accuracy = {accuracy:.2%}")

    # Test different contamination values
    contamination_list = [0.05, 0.1, 0.15, 0.2]
    print("\nEffect of contamination:")
    for cont in contamination_list:
        iso_forest = IsolationForest(contamination=cont, random_state=42)
        iso_forest.fit(X)
        y_pred = iso_forest.predict(X)
        accuracy = np.sum(y_pred == y_true) / len(y_true)
        n_outliers_pred = np.sum(y_pred == -1)
        print(f"  contamination={cont:.2f}: Accuracy = {accuracy:.2%}, "
              f"Predicted outliers = {n_outliers_pred}")


def example_multidimensional():
    """
    Example with higher-dimensional data.
    """
    print("\n" + "=" * 60)
    print("Example 4: Multi-dimensional Data")
    print("=" * 60)

    np.random.seed(42)

    # Generate 5D normal data
    n_samples = 500
    n_outliers = 50
    n_features = 5

    X_inliers = np.random.randn(n_samples, n_features) * 0.5
    X_outliers = np.random.uniform(low=-5, high=5, size=(n_outliers, n_features))

    X = np.vstack([X_inliers, X_outliers])
    y_true = np.hstack([np.ones(n_samples), -np.ones(n_outliers)])

    # Shuffle
    shuffle_idx = np.random.permutation(len(X))
    X = X[shuffle_idx]
    y_true = y_true[shuffle_idx]

    print(f"Data shape: {X.shape}")

    # Fit Isolation Forest
    iso_forest = IsolationForest(
        n_estimators=100,
        contamination=0.1,
        random_state=42
    )
    iso_forest.fit(X)
    y_pred = iso_forest.predict(X)

    accuracy = np.sum(y_pred == y_true) / len(y_true)
    print(f"Accuracy: {accuracy:.2%}")

    # Show some sample predictions
    print("\nSample predictions:")
    for i in range(5):
        score = iso_forest.score_samples(X[i:i+1])[0]
        print(f"  Sample {i}: True={int(y_true[i]):2d}, "
              f"Pred={int(y_pred[i]):2d}, Score={score:.3f}")


if __name__ == "__main__":
    # Run examples
    X, y_true, y_pred, scores = example_basic_usage()

    try:
        example_visualization(X, y_true, y_pred, scores)
    except Exception as e:
        print(f"\nVisualization skipped (matplotlib may not be available): {e}")

    example_parameter_tuning()
    example_multidimensional()

    print("\n" + "=" * 60)
    print("All examples completed!")
    print("=" * 60)
