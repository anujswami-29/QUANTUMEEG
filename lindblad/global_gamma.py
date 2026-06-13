import numpy as np
import os
from qutip import Qobj, mesolve

rho_folder = "../results/rho_matrices"

# load filenames
files = sorted(
    [f for f in os.listdir(rho_folder) if f.endswith(".npy")],
    key=lambda x: int(x.split("_")[1].split(".")[0])
)

# use first 500 pairs initially
max_pairs = 500

best_gamma = None
best_error = float("inf")

L = Qobj(np.diag([1,0,0,0,0,0,0,0]))

print("Searching...")

for gamma in np.linspace(0.001, 1.0, 100):

    total_error = 0.0

    for i in range(min(max_pairs, len(files)-1)):

        rho1 = np.load(
            os.path.join(rho_folder, files[i])
        )

        rho2 = np.load(
            os.path.join(rho_folder, files[i+1])
        )

        rho0 = Qobj(rho1)

        result = mesolve(
            H=0*rho0,
            rho0=rho0,
            tlist=[0,1],
            c_ops=[np.sqrt(gamma)*L]
        )

        rho_pred = result.states[-1].full()

        error = np.linalg.norm(
            rho2 - rho_pred,
            ord='fro'
        )

        total_error += error

    if total_error < best_error:
        best_error = total_error
        best_gamma = gamma

    print(
        f"gamma={gamma:.3f}  error={total_error:.4f}"
    )

print("\n===================")
print("BEST GAMMA")
print(best_gamma)

print("\nBEST TOTAL ERROR")
print(best_error)