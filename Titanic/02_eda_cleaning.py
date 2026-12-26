# Cell 1: Imports and Configuration
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px  # Added Plotly as suggested by the maintainer

# Set visual style for Seaborn plots
sns.set_theme(style="whitegrid")



# Cell 2: Data Loading
# Load the dataset from the project's data directory
df = pd.read_csv("Titanic/data/titanic.csv")
print(f"Original shape: {df.shape}")

# Display the first 5 rows to verify the data structure
df.head()

print("Missing values before cleaning:")
print(df.isnull().sum())
print(f"\nTotal missing: {df.isnull().sum().sum()}")