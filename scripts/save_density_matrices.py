import os
import numpy as np
import mne

# Project root directory
base_dir = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

data_folder = os.path.join(
    base_dir,
    "data",
    "chb01"
)

save_folder = os.path.join(
    base_dir,
    "results",
    "rho_matrices"
)

os.makedirs(save_folder, exist_ok=True)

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

window_id = 0

for file in os.listdir(data_folder):

    if not file.endswith(".edf"):
        continue

    print(f"Processing {file}")

    path = os.path.join(data_folder, file)

    raw = mne.io.read_raw_edf(
        path,
        preload=True,
        verbose=False
    )

    raw.pick(selected_channels)

    data = raw.get_data()

    n_windows = data.shape[1] // 256

    for w in range(n_windows):

        start = w * 256
        end = start + 256

        X = data[:, start:end]

        X = X - X.mean(axis=1, keepdims=True)

        std = X.std(axis=1, keepdims=True)

        if np.any(std == 0):
            continue

        X = X / std

        C = np.cov(X)

        rho = C / np.trace(C)

        np.save(
            os.path.join(
                save_folder,
                f"rho_{window_id}.npy"
            ),
            rho
        )

        window_id += 1

print("\nSaved:", window_id)
print("Location:", save_folder)