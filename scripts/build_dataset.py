import os
import mne
import numpy as np
import pandas as pd

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

data_dir = os.path.join(base_dir, "data", "chb01")
results_dir = os.path.join(base_dir, "results")

os.makedirs(results_dir, exist_ok=True)

selected_channels = [
    "FP1-F7",
    "F7-T7",
    "T7-P7",
    "P7-O1",
    "FP2-F8",
    "F8-T8",
    "T8-P8-0",
    "P8-O2"
]

records = []

edf_files = sorted(
    [f for f in os.listdir(data_dir) if f.endswith(".edf")]
)

for edf_file in edf_files:

    print(f"Processing {edf_file}")

    file_path = os.path.join(data_dir, edf_file)

    raw = mne.io.read_raw_edf(
        file_path,
        preload=True,
        verbose=False
    )

    raw.pick(selected_channels)

    data = raw.get_data()

    sfreq = int(raw.info["sfreq"])

    n_windows = data.shape[1] // sfreq

    for w in range(n_windows):

        start = w * sfreq
        end = start + sfreq

        X = data[:, start:end]

        X = X - X.mean(axis=1, keepdims=True)

        std = X.std(axis=1, keepdims=True)

        if np.any(std == 0):
            continue

        X = X / std

        C = np.cov(X)

        rho = C / np.trace(C)

        purity = np.trace(rho @ rho).real

        eigvals = np.linalg.eigvalsh(rho)
        eigvals = eigvals[eigvals > 1e-12]

        entropy = -np.sum(
            eigvals * np.log2(eigvals)
        )

        records.append({
            "file": edf_file,
            "window": w,
            "purity": float(purity),
            "entropy": float(entropy)
        })

df = pd.DataFrame(records)

output_file = os.path.join(
    results_dir,
    "quantum_features.csv"
)

df.to_csv(output_file, index=False)

print("\nDone.")
print(df.head())

print(f"\nSaved to:\n{output_file}")
print(f"\nTotal windows: {len(df)}")