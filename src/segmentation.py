import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

def segment_customers(rfm: pd.DataFrame, k=6):

    # Select features
    X = rfm[["Recency", "Frequency", "Monetary"]].copy()

    # Limit very large Monetary values
    X["Monetary"] = X["Monetary"].clip(upper=10000)

    # Feature Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Finding Optimal K (Elbow Method)

    inertia_values = []

    k_range = range(1, 11)

    for i in k_range:
        km = KMeans(
            n_clusters=i,
            init="k-means++",
            max_iter=300,
            random_state=42
        )

        km.fit(X_scaled)

        inertia_values.append(km.inertia_)

    # Plot Elbow Graph
    plt.figure(figsize=(8,5))
    plt.plot(k_range, inertia_values, marker="o")
    plt.title("Elbow Method")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Inertia")
    plt.grid(True)
    plt.show()

    # K-Means Clustering
    kmeans = KMeans(
        n_clusters=k,
        init="k-means++",
        max_iter=300,
        random_state=42
    )

    # Train Model
    kmeans.fit(X_scaled)

    # Assign Cluster
    rfm["Segment"] = kmeans.labels_

    # Evaluate Model
    score = silhouette_score(X_scaled, rfm["Segment"])

    print(f"Silhouette Score: {score:.3f}")

    # Cluster Summary
    profile = (
        rfm.groupby("Segment")[["Recency", "Frequency", "Monetary"]]
        .mean()
        .round(2)
    )

    print("\nCluster Profile")
    print(profile)

    return rfm, kmeans, scaler