import numpy as np

rho1 = np.load(
    "../results/rho_matrices/rho_0.npy"
)

rho2 = np.load(
    "../results/rho_matrices/rho_1.npy"
)

error = np.linalg.norm(
    rho2 - rho1,
    ord='fro'
)

print(error)