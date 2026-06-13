import pandas as pd

features = pd.read_csv("../results/quantum_features.csv")
labels = pd.read_csv("../results/labels.csv")

print("FEATURE FILES")
print(features["file"].unique())

print("\nLABEL FILES")
print(labels["file"].unique())