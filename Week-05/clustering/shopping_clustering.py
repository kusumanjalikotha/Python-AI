
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA

# Generate the same 30 shopping records as Step 6
rng = np.random.default_rng(42)

group1 = rng.normal([3, 100], [0.7, 15], size=(10, 2))
group2 = rng.normal([8, 300], [0.7, 20], size=(10, 2))
group3 = rng.normal([15, 600], [1.0, 25], size=(10, 2))

X = np.vstack([group1, group2, group3])

# Scale the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Convert the scaled data into two PCA coordinates
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

models = {
    "K-Means": KMeans(
        n_clusters=3,
        n_init=10,
        random_state=42
    ),
    "Hierarchical": AgglomerativeClustering(n_clusters=3),
    "DBSCAN": DBSCAN(eps=0.35, min_samples=3)
}

print("SHOPPING CUSTOMER CLUSTERING COMPARISON")
print("---------------------------------------")
print("Total records:", len(X))
print("Features: Visits and Spending")
print("PCA output shape:", X_pca.shape)
print(
    "PCA explained variance:",
    np.round(pca.explained_variance_ratio_, 3)
)

for name, model in models.items():
    labels = model.fit_predict(X_scaled)

    unique_labels, counts = np.unique(labels, return_counts=True)

    print("\nAlgorithm:", name)
    print("Cluster counts:", dict(zip(unique_labels, counts)))

    if name == "DBSCAN":
        noise_count = int(np.sum(labels == -1))
        print("Noise points:", noise_count)

    if name == "K-Means":
        original_centres = scaler.inverse_transform(
            model.cluster_centers_
        )
        print("Cluster centres (visits, spending):")
        print(np.round(original_centres, 2))

    # Plot clusters using PCA coordinates
    plt.figure(figsize=(7, 5))
    plt.scatter(
        X_pca[:, 0],
        X_pca[:, 1],
        c=labels,
        cmap="tab10",
        s=55
    )
    plt.title(name + " - Shopping Clusters using PCA")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.grid(True)
    plt.tight_layout()

    filename = name.lower().replace(" ", "_") + "_pca.png"
    plt.savefig("outputs/" + filename)
    plt.close()

# Controlled experiment: change only DBSCAN eps
print("\nDBSCAN PARAMETER EXPERIMENT")
print("---------------------------")

for eps_value in [0.35, 0.20]:
    model = DBSCAN(eps=eps_value, min_samples=3)
    labels = model.fit_predict(X_scaled)

    cluster_count = len(set(labels)) - (1 if -1 in labels else 0)
    noise_count = int(np.sum(labels == -1))

    print(
        "eps:", eps_value,
        "| Clusters:", cluster_count,
        "| Noise points:", noise_count
    )

print("\nClustering plots saved in the outputs folder.")
