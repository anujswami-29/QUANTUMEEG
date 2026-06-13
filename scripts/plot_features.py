import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results/quantum_features.csv")

plt.figure(figsize=(10,5))
plt.hist(df["purity"], bins=50)
plt.title("Purity Distribution")
plt.xlabel("Purity")
plt.ylabel("Count")
plt.show()

plt.figure(figsize=(10,5))
plt.hist(df["entropy"], bins=50)
plt.title("Entropy Distribution")
plt.xlabel("Entropy")
plt.ylabel("Count")
plt.show()