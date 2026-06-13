import pandas as pd

rows = []

# --------------------------------
# chb01_01
# --------------------------------

for w in range(3600):
    rows.append([
        "chb01_01.edf",
        w,
        0
    ])

# --------------------------------
# chb01_02
# --------------------------------

for w in range(3600):
    rows.append([
        "chb01_02.edf",
        w,
        0
    ])

# --------------------------------
# chb01_03
# seizure: 2996-3036
# --------------------------------

for w in range(3600):

    label = 0

    if 2996 <= w <= 3036:
        label = 1

    rows.append([
        "chb01_03.edf",
        w,
        label
    ])

# --------------------------------
# chb01_04
# seizure: 1467-1494
# --------------------------------

for w in range(3600):

    label = 0

    if 1467 <= w <= 1494:
        label = 1

    rows.append([
        "chb01_04.edf",
        w,
        label
    ])

df = pd.DataFrame(
    rows,
    columns=[
        "file",
        "window",
        "label"
    ]
)

df.to_csv(
    "../results/labels.csv",
    index=False
)

print(df["label"].value_counts())
print("\nSaved labels.csv")