"""
Unit tests for Isolation Forest implementation.
"""

import numpy as np
from isolation_forest import IsolationForest, IsolationTree


def test_isolation_tree_creation():
    """Test that an isolation tree can be created and fitted."""
    print("Testing IsolationTree creation...")
    X = np.random.randn(100, 2)
    tree = IsolationTree(height_limit=10)
    tree.fit(X)
    assert tree.size == 100
    print("  ✓ IsolationTree created successfully")


def test_isolation_tree_path_length():
    """Test that path lengths can be calculated."""
    print("Testing IsolationTree path length calculation...")
    X = np.random.randn(50, 2)
    tree = IsolationTree(height_limit=8)
    tree.fit(X)

    # Test path length for a single sample
    path_len = tree.path_length(X[0])
    assert path_len > 0
    assert path_len <= 8 + IsolationTree._c(50)
    print(f"  ✓ Path length calculated: {path_len:.2f}")


def test_isolation_forest_fit():
    """Test that Isolation Forest can be fitted."""
    print("Testing IsolationForest fit...")
    X = np.random.randn(200, 3)
    iso_forest = IsolationForest(n_estimators=10, random_state=42)
    iso_forest.fit(X)

    assert len(iso_forest.trees) == 10
    assert iso_forest.score_threshold is not None
    print("  ✓ IsolationForest fitted successfully")


def test_isolation_forest_predict():
    """Test that predictions work correctly."""
    print("Testing IsolationForest predict...")

    # Create data with clear inliers and outliers
    np.random.seed(42)
    X_inliers = np.random.randn(100, 2) * 0.5
    X_outliers = np.random.uniform(-5, 5, (10, 2))
    X = np.vstack([X_inliers, X_outliers])

    iso_forest = IsolationForest(contamination=0.1, random_state=42)
    iso_forest.fit(X)
    predictions = iso_forest.predict(X)

    # Check that predictions are either 1 or -1
    assert set(np.unique(predictions)) <= {-1, 1}

    # Check that approximately 10% are predicted as outliers
    n_outliers = np.sum(predictions == -1)
    expected_outliers = int(0.1 * len(X))
    assert abs(n_outliers - expected_outliers) <= 5

    print(f"  ✓ Predictions generated: {n_outliers} outliers detected")


def test_isolation_forest_score_samples():
    """Test that anomaly scores are calculated correctly."""
    print("Testing IsolationForest score_samples...")
    X = np.random.randn(50, 2)
    iso_forest = IsolationForest(n_estimators=20, random_state=42)
    iso_forest.fit(X)

    scores = iso_forest.score_samples(X)

    # Scores should be between 0 and 1
    assert np.all(scores >= 0)
    assert np.all(scores <= 1)

    # Add a clear outlier
    outlier = np.array([[10, 10]])
    outlier_score = iso_forest.score_samples(outlier)[0]

    print(f"  ✓ Scores calculated (range: [{scores.min():.3f}, {scores.max():.3f}])")
    print(f"    Outlier score: {outlier_score:.3f}")


def test_isolation_forest_decision_function():
    """Test decision function."""
    print("Testing IsolationForest decision_function...")
    X = np.random.randn(50, 2)
    iso_forest = IsolationForest(random_state=42)
    iso_forest.fit(X)

    decision_scores = iso_forest.decision_function(X)
    anomaly_scores = iso_forest.score_samples(X)

    # Decision function should be negative of anomaly scores
    assert np.allclose(decision_scores, -anomaly_scores)
    print("  ✓ Decision function works correctly")


def test_isolation_forest_fit_predict():
    """Test fit_predict convenience method."""
    print("Testing IsolationForest fit_predict...")
    X = np.random.randn(100, 2)
    iso_forest = IsolationForest(random_state=42)

    predictions = iso_forest.fit_predict(X)

    assert len(predictions) == len(X)
    assert set(np.unique(predictions)) <= {-1, 1}
    print("  ✓ fit_predict works correctly")


def test_reproducibility():
    """Test that results are reproducible with same random_state."""
    print("Testing reproducibility...")
    X = np.random.randn(100, 2)

    iso_forest1 = IsolationForest(n_estimators=50, random_state=42)
    iso_forest1.fit(X)
    pred1 = iso_forest1.predict(X)

    iso_forest2 = IsolationForest(n_estimators=50, random_state=42)
    iso_forest2.fit(X)
    pred2 = iso_forest2.predict(X)

    assert np.array_equal(pred1, pred2)
    print("  ✓ Results are reproducible")


def test_edge_cases():
    """Test edge cases."""
    print("Testing edge cases...")

    # Single sample
    X_single = np.array([[1, 2]])
    iso_forest = IsolationForest(n_estimators=10, random_state=42)
    iso_forest.fit(X_single)
    pred = iso_forest.predict(X_single)
    assert len(pred) == 1
    print("  ✓ Single sample handled")

    # High dimensional data
    X_high_dim = np.random.randn(50, 20)
    iso_forest = IsolationForest(random_state=42)
    iso_forest.fit(X_high_dim)
    pred = iso_forest.predict(X_high_dim)
    assert len(pred) == 50
    print("  ✓ High-dimensional data handled")


def test_contamination_parameter():
    """Test that contamination parameter affects predictions."""
    print("Testing contamination parameter...")
    X = np.random.randn(100, 2)

    # Low contamination
    iso_forest_low = IsolationForest(contamination=0.05, random_state=42)
    iso_forest_low.fit(X)
    pred_low = iso_forest_low.predict(X)
    n_outliers_low = np.sum(pred_low == -1)

    # High contamination
    iso_forest_high = IsolationForest(contamination=0.2, random_state=42)
    iso_forest_high.fit(X)
    pred_high = iso_forest_high.predict(X)
    n_outliers_high = np.sum(pred_high == -1)

    assert n_outliers_high > n_outliers_low
    print(f"  ✓ Contamination affects predictions (low: {n_outliers_low}, high: {n_outliers_high})")


def run_all_tests():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("Running Isolation Forest Tests")
    print("=" * 60 + "\n")

    tests = [
        test_isolation_tree_creation,
        test_isolation_tree_path_length,
        test_isolation_forest_fit,
        test_isolation_forest_predict,
        test_isolation_forest_score_samples,
        test_isolation_forest_decision_function,
        test_isolation_forest_fit_predict,
        test_reproducibility,
        test_edge_cases,
        test_contamination_parameter,
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f"  ✗ FAILED: {e}")
            failed += 1
        except Exception as e:
            print(f"  ✗ ERROR: {e}")
            failed += 1
        print()

    print("=" * 60)
    print(f"Test Results: {passed} passed, {failed} failed")
    print("=" * 60 + "\n")

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)
