"""
Week 2: Exploratory Data Analysis of the Iris Dataset
Libraries: Pandas, NumPy, Matplotlib
Run in Google Colab or locally after placing iris_dataset.csv beside this file.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Import data
df = pd.read_csv("iris_dataset.csv")
print("First five rows:")
print(df.head())
print("\nDataset shape:", df.shape)
print("\nData types:")
print(df.dtypes)
print("\nSummary statistics:")
print(df.describe())

# 2. Check missing values and duplicates
print("\nMissing values by column:")
print(df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())

# If a future dataset contains missing numeric values, fill with column medians.
numeric_columns = df.select_dtypes(include=np.number).columns
for column in numeric_columns:
    if df[column].isnull().any():
        df[column] = df[column].fillna(df[column].median())

# Remove exact duplicate rows.
df = df.drop_duplicates()
print("\nShape after cleaning:", df.shape)

# 3. Filter and sort
long_petals = df[df["petal length (cm)"] > 5]
print("\nFlowers with petal length > 5 cm:")
print(long_petals.sort_values("petal length (cm)", ascending=False).head())

# 4. Group and aggregate
print("\nAverage measurements by species:")
print(df.groupby("species")[numeric_columns].agg(["mean", "min", "max"]).round(2))

# 5. Analyze relationships
correlation = df[numeric_columns].corr()
print("\nCorrelation matrix:")
print(correlation.round(2))

# NumPy example: calculate overall mean petal length.
mean_petal_length = np.mean(df["petal length (cm)"])
print("\nOverall mean petal length:", round(mean_petal_length, 2), "cm")

# 6. Visualizations
plt.figure(figsize=(8, 5))
for species in df["species"].unique():
    subset = df[df["species"] == species]
    plt.scatter(subset["petal length (cm)"], subset["petal width (cm)"], label=species)
plt.title("Petal Length vs Petal Width")
plt.xlabel("Petal length (cm)")
plt.ylabel("Petal width (cm)")
plt.legend()
plt.tight_layout()
plt.show()

df.groupby("species")[["sepal length (cm)", "petal length (cm)"]].mean().plot(kind="bar")
plt.title("Average Sepal and Petal Length by Species")
plt.ylabel("Length (cm)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

plt.figure(figsize=(7, 5))
plt.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(label="Correlation")
plt.xticks(range(len(numeric_columns)), numeric_columns, rotation=45, ha="right")
plt.yticks(range(len(numeric_columns)), numeric_columns)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

# 7. Save cleaned data
df.to_csv("iris_cleaned.csv", index=False)
print("\nAnalysis completed. Cleaned data saved as iris_cleaned.csv.")
