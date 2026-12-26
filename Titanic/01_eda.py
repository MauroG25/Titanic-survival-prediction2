import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10,6)
plt.rcParams["figure.dpi"] = 100


df = pd.read_csv("Titanic/data/titanic.csv")

print(df.info())


missing = pd.DataFrame({
    "Missing count": df.isnull().sum(),
    "Missing %": df.isnull().sum() / len(df) * 100

})

missing =  missing[missing["Missing count"] > 0].sort_values(by="Missing %", ascending=False)
print(missing)

#visualize missing values
plt.figure(figsize=(12,6))
sns.barplot(x=df.columns, y=df.isnull().sum())
plt.title("Missing Values Percentage by Feature")
plt.xlabel("Features")
plt.ylabel("Missing Values Count")
plt.xticks(rotation=45)
plt.show()

# Survival distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Count plot
survived_counts = df["Survived"].value_counts()
axes[0].bar(["Did Not Survive (0)", "Survived (1)"], survived_counts.values,
            color=["#e74c3c", "#2ecc71"])
axes[0].set_title("Survival Count")
axes[0].set_ylabel("Count")
for i, v in enumerate(survived_counts.values):
    axes[0].text(i, v + 10, str(v), ha="center", fontweight="bold")

# Pie chart
axes[1].pie(survived_counts.values, labels=["Did Not Survive", "Survived"],
            autopct="%1.1f%%", colors=["#e74c3c", "#2ecc71"],
            startangle=90, explode=(0.05, 0.05))
axes[1].set_title("Survival Percentage")

plt.suptitle("Target Variable Distribution", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.show()

print(f"\nSurvival rate: {df['Survived'].mean():.2%}")
print(f"Death rate: {1 - df['Survived'].mean():.2%}")