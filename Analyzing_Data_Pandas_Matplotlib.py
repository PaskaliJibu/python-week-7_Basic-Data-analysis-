# ------------------------------------------------------
# 📓 Analyzing Data with Pandas and Visualizing Results with Matplotlib
# ------------------------------------------------------

# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# ------------------------------------------------------
# 1. Load and Explore the Dataset
# ------------------------------------------------------
try:
    iris = load_iris(as_frame=True)
    df = iris.frame
    df["species"] = df["target"].map(dict(zip(range(3), iris.target_names)))

    print("First 5 rows:")
    print(df.head())

    print("\nDataset Info:")
    print(df.info())

    print("\nMissing Values:")
    print(df.isnull().sum())

    # Fill missing if any (not expected in Iris)
    df = df.fillna(df.mean(numeric_only=True))

except Exception as e:
    print(f"Error loading dataset: {e}")

# ------------------------------------------------------
# 2. Basic Data Analysis
# ------------------------------------------------------
print("\nStatistical Summary:")
print(df.describe())

print("\nMean values by species:")
print(df.groupby("species").mean())

# ------------------------------------------------------
# 3. Data Visualization
# ------------------------------------------------------
plt.style.use("seaborn-v0_8")

# 1. Line chart (Sepal length across samples)
plt.figure(figsize=(8,5))
plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length")
plt.title("Line Chart: Sepal Length Across Samples")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2. Bar chart (Average petal length per species)
plt.figure(figsize=(8,5))
sns.barplot(x="species", y="petal length (cm)", data=df, estimator="mean")
plt.title("Bar Chart: Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3. Histogram (Sepal width distribution)
plt.figure(figsize=(8,5))
plt.hist(df["sepal width (cm)"], bins=20, color="skyblue", edgecolor="black")
plt.title("Histogram: Sepal Width Distribution")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter plot (Sepal length vs Petal length)
plt.figure(figsize=(8,5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df, palette="deep")
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()

# ------------------------------------------------------
# 4. Findings & Conclusion
# ------------------------------------------------------
print("\nFindings & Conclusion:")
print("- Iris-virginica is characterized by larger petals compared to other species.")
print("- Iris-setosa is distinct with smaller petal size.")
print("- Scatter plots show that species can be separated visually by petal length and sepal length.")
print("- The dataset is clean, simple, and useful for demonstrating classification concepts in machine learning.")
