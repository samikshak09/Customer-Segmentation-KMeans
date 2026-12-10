"""
Customer Segmentation Using Unsupervised Learning (K-Means)
=============================================================
Dataset: Mall_Customers.csv (Kaggle) - CustomerID, Gender, Age,
Annual Income (k$), Spending Score (1-100)
Download: https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python
Place the CSV in the same folder as this script, named "Mall_Customers.csv"
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# -------------------------------------------------------------
# STEP 1: Load and understand the dataset
# -------------------------------------------------------------
df = pd.read_csv("Mall_Customers.csv")

print("Shape:", df.shape)
print("\nColumn info:")
print(df.info())
print("\nFirst 5 rows:")
print(df.head())
print("\nMissing values per column:")
print(df.isnull().sum())

# -------------------------------------------------------------
# STEP 2: Clean and prepare the data
# -------------------------------------------------------------
# Drop CustomerID - it's an identifier, not a feature
df = df.drop(columns=["CustomerID"])

# Rename columns for easier access (adjust if your CSV headers differ)
df.rename(columns={
    "Annual Income (k$)": "AnnualIncome",
    "Spending Score (1-100)": "SpendingScore"
}, inplace=True)

# Encode Gender numerically (optional - only needed if you cluster on it)
df["Gender"] = df["Gender"].map({"Male": 0, "Female": 1})

# Features we'll cluster on
features = ["AnnualIncome", "SpendingScore"]
X = df[features]

# -------------------------------------------------------------
# STEP 3: Exploratory Data Analysis (EDA)
# -------------------------------------------------------------
plt.figure(figsize=(6, 4))
sns.scatterplot(data=df, x="AnnualIncome", y="SpendingScore")
plt.title("Annual Income vs Spending Score")
plt.tight_layout()
plt.savefig("eda_income_vs_spending.png")
plt.close()

plt.figure(figsize=(6, 4))
sns.histplot(df["Age"], bins=20, kde=True)
plt.title("Age Distribution")
plt.tight_layout()
plt.savefig("eda_age_distribution.png")
plt.close()

# -------------------------------------------------------------
# STEP 4: Scale the features
# -------------------------------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -------------------------------------------------------------
# STEP 5: Find the optimal number of clusters (k)
# -------------------------------------------------------------
inertia = []
silhouette_scores = []
k_range = range(2, 11)

for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    inertia.append(km.inertia_)
    silhouette_scores.append(silhouette_score(X_scaled, labels))

# Elbow plot
plt.figure(figsize=(6, 4))
plt.plot(list(k_range), inertia, marker="o")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.tight_layout()
plt.savefig("elbow_method.png")
plt.close()

# Silhouette score plot
plt.figure(figsize=(6, 4))
plt.plot(list(k_range), silhouette_scores, marker="o", color="green")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Scores")
plt.tight_layout()
plt.savefig("silhouette_scores.png")
plt.close()

print("\nInertia per k:", dict(zip(k_range, inertia)))
print("Silhouette score per k:", dict(zip(k_range, silhouette_scores)))

# -------------------------------------------------------------
# STEP 6: Apply K-Means with chosen k
# -------------------------------------------------------------
# Based on the elbow/silhouette plots for this dataset, k=5 is typical.
# Change this if your plots suggest a different value.
OPTIMAL_K = 5

kmeans = KMeans(n_clusters=OPTIMAL_K, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)

# -------------------------------------------------------------
# STEP 7: Visualize and interpret clusters
# -------------------------------------------------------------
plt.figure(figsize=(7, 5))
sns.scatterplot(
    data=df, x="AnnualIncome", y="SpendingScore",
    hue="Cluster", palette="Set2", s=70
)
plt.title(f"Customer Segments (k={OPTIMAL_K})")
plt.tight_layout()
plt.savefig("final_clusters.png")
plt.close()

# -------------------------------------------------------------
# STEP 8: Summarize business insights
# -------------------------------------------------------------
cluster_summary = df.groupby("Cluster")[features + ["Age"]].mean().round(1)
cluster_summary["Count"] = df["Cluster"].value_counts().sort_index()
print("\nCluster profiles:")
print(cluster_summary)

cluster_summary.to_csv("cluster_summary.csv")

print("\nDone. Outputs saved: eda_income_vs_spending.png, "
      "eda_age_distribution.png, elbow_method.png, "
      "silhouette_scores.png, final_clusters.png, cluster_summary.csv")
