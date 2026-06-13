import numpy as np
import os

rho_folder = "../results/rho_matrices"

files = sorted(
    [f for f in os.listdir(rho_folder) if f.endswith(".npy")],
    key=lambda x: int(x.split("_")[1].split(".")[0])
)

max_pairs = 500

total_error = 0

for i in range(min(max_pairs, len(files)-1)):

    rho1 = np.load(
        os.path.join(rho_folder, files[i])
    )

    rho2 = np.load(
        os.path.join(rho_folder, files[i+1])
    )

    error = np.linalg.norm(
        rho2-rho1,
        ord="fro"
    )

    total_error += error

print("Baseline Total Error:")
print(total_error)