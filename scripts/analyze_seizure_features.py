import pandas as pd

df = pd.read_csv("../results/final_dataset.csv")

normal = df[df["label"] == 0]
seizure = df[df["label"] == 1]

print("NORMAL")

print("Purity Mean:")
print(normal["purity"].mean())

print("Entropy Mean:")
print(normal["entropy"].mean())

print("\n-----------------\n")

print("SEIZURE")

print("Purity Mean:")
print(seizure["purity"].mean())

print("Entropy Mean:")
print(seizure["entropy"].mean())