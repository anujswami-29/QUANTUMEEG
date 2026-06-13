import pandas as pd

df = pd.read_csv("results/quantum_features.csv")

print(df.describe())

print("\nAverage Purity:")
print(df["purity"].mean())

print("\nAverage Entropy:")
print(df["entropy"].mean())
