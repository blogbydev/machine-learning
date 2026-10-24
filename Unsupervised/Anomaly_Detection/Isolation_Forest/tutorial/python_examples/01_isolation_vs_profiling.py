"""
Concept 1: Visualizing Isolation vs. Profiling
==============================================

This script demonstrates the fundamental difference between:
1. Profiling approach (learning normal behavior)
2. Isolation approach (directly isolating anomalies)
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# Set random seed for reproducibility
np.random.seed(42)

# Generate data: normal points + anomalies
n_normal = 100
n_anomalies = 3

# Normal points: clustered around origin
normal_points = np.random.randn(n_normal, 2) * 0.5

# Anomalies: far from the cluster
anomalies = np.array([
    [3.0, 3.5],
    [-3.5, 2.0],
    [2.5, -3.0]
])

# Combine data
X = np.vstack([normal_points, anomalies])
labels = np.array([0] * n_normal + [1] * n_anomalies)

print("=" * 60)
print("CONCEPT 1: ISOLATION vs PROFILING")
print("=" * 60)

# Simulate random partitioning to isolate a normal point
def count_partitions_to_isolate(point, all_points, max_partitions=20):
    """
    Simulate random partitioning until the point is isolated.
    Returns number of partitions needed.
    """
    current_points = all_points.copy()
    partitions = []

    for i in range(max_partitions):
        if len(current_points) == 1:
            return i, partitions

        # Randomly select a dimension and split value
        dim = np.random.randint(0, 2)
        min_val = current_points[:, dim].min()
        max_val = current_points[:, dim].max()

        if min_val == max_val:
            return i, partitions

        split_val = np.random.uniform(min_val, max_val)

        # Keep only the partition containing our target point
        if point[dim] < split_val:
            current_points = current_points[current_points[:, dim] < split_val]
            partitions.append((dim, split_val, 'left'))
        else:
            current_points = current_points[current_points[:, dim] >= split_val]
            partitions.append((dim, split_val, 'right'))

    return max_partitions, partitions

# Test on a normal point vs anomaly
normal_idx = 50
anomaly_idx = n_normal  # First anomaly

print("\n1. Isolating a NORMAL point (from dense cluster):")
print(f"   Point: {normal_points[normal_idx]}")
partitions_normal, splits_normal = count_partitions_to_isolate(
    normal_points[normal_idx], X
)
print(f"   Partitions needed: {partitions_normal}")

print("\n2. Isolating an ANOMALY point (isolated outlier):")
print(f"   Point: {anomalies[0]}")
partitions_anomaly, splits_anomaly = count_partitions_to_isolate(
    anomalies[0], X
)
print(f"   Partitions needed: {partitions_anomaly}")

print("\n" + "=" * 60)
print(f"RESULT: Anomaly required {partitions_anomaly} partitions")
print(f"        Normal point required {partitions_normal} partitions")
print(f"        Anomaly is {partitions_normal/partitions_anomaly:.1f}x easier to isolate!")
print("=" * 60)

# Visualization
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Plot 1: Original data
ax = axes[0]
ax.scatter(normal_points[:, 0], normal_points[:, 1],
          c='blue', alpha=0.6, label='Normal', s=50)
ax.scatter(anomalies[:, 0], anomalies[:, 1],
          c='red', marker='^', s=200, label='Anomalies',
          edgecolors='black', linewidths=2)
ax.set_title('Original Data\nAnomalies are "Few and Different"', fontsize=12, fontweight='bold')
ax.set_xlabel('Feature 1')
ax.set_ylabel('Feature 2')
ax.legend()
ax.grid(True, alpha=0.3)
ax.axis('equal')

# Plot 2: Profiling approach (distance/density based)
ax = axes[1]
ax.scatter(normal_points[:, 0], normal_points[:, 1],
          c='blue', alpha=0.6, label='Normal', s=50)
ax.scatter(anomalies[:, 0], anomalies[:, 1],
          c='red', marker='^', s=200, label='Anomalies',
          edgecolors='black', linewidths=2)

# Draw circles around normal region (profiling)
circle = plt.Circle((0, 0), 1.5, color='green', fill=False,
                    linewidth=3, linestyle='--', label='Normal Profile')
ax.add_patch(circle)

ax.set_title('Profiling Approach\n"Learn normal, flag deviations"',
            fontsize=12, fontweight='bold')
ax.set_xlabel('Feature 1')
ax.set_ylabel('Feature 2')
ax.legend()
ax.grid(True, alpha=0.3)
ax.axis('equal')
ax.text(0, -4.5, 'Requires learning\nthe normal distribution',
       ha='center', fontsize=10, bbox=dict(boxstyle='round', facecolor='wheat'))

# Plot 3: Isolation approach with partitions
ax = axes[2]
ax.scatter(normal_points[:, 0], normal_points[:, 1],
          c='blue', alpha=0.6, label='Normal', s=50)
ax.scatter(anomalies[:, 0], anomalies[:, 1],
          c='red', marker='^', s=200, label='Anomalies',
          edgecolors='black', linewidths=2)

# Show first few random partitions
np.random.seed(42)
for i in range(3):
    dim = np.random.randint(0, 2)
    split = np.random.uniform(-4, 4)
    if dim == 0:  # vertical line
        ax.axvline(split, color='purple', alpha=0.5, linewidth=2, linestyle='-')
    else:  # horizontal line
        ax.axhline(split, color='purple', alpha=0.5, linewidth=2, linestyle='-')

ax.set_title('Isolation Approach\n"Directly isolate anomalies"',
            fontsize=12, fontweight='bold')
ax.set_xlabel('Feature 1')
ax.set_ylabel('Feature 2')
ax.legend()
ax.grid(True, alpha=0.3)
ax.axis('equal')
ax.text(0, -4.5, 'Random partitions isolate\nanomalies faster!',
       ha='center', fontsize=10, bbox=dict(boxstyle='round', facecolor='lightblue'))

plt.tight_layout()
plt.savefig('../images/01_isolation_vs_profiling.png', dpi=150, bbox_inches='tight')
print("\nVisualization saved to: ../images/01_isolation_vs_profiling.png")

plt.show()

print("\n" + "=" * 60)
print("KEY TAKEAWAY:")
print("=" * 60)
print("Anomalies are 'few and different' → easier to isolate")
print("Normal points are 'many and similar' → harder to isolate")
print("This forms the BASIS of Isolation Forest!")
print("=" * 60)