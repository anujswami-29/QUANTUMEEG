import pandas as pd
features = pd.read_csv(
    "../results/quantum_features.csv"
)

features["file"] = (
    features["file"]
    .str.replace(" (1)", "", regex=False)

)

labels = pd.read_csv(
    "../results/labels.csv"
)

dataset = pd.merge(
    features,
    labels,
    on=["file", "window"]
)

dataset.to_csv(
    "../results/final_dataset.csv",
    index=False
)

print(dataset.head())

print("\nShape:")
print(dataset.shape)

print("\nLabel Counts:")
print(dataset["label"].value_counts())