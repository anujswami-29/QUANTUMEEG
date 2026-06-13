import numpy as np

rho1 = np.load(
    "../results/rho_matrices/rho_0.npy"
)

rho2 = np.load(
    "../results/rho_matrices/rho_1.npy"
)

print(rho1.shape)
print(rho2.shape)