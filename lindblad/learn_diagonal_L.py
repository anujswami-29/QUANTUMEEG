import numpy as np
import os

from scipy.optimize import minimize
from qutip import Qobj, mesolve

rho_folder = "../results/rho_matrices"

files = sorted(
    [f for f in os.listdir(rho_folder) if f.endswith(".npy")],
    key=lambda x: int(x.split("_")[1].split(".")[0])
)

max_pairs = 100

gamma = 1.0

# -------------------------------------------------
# Loss Function
# -------------------------------------------------

def loss_function(params):

    total_error = 0.0

    L_matrix = np.diag(params)

    L = Qobj(L_matrix)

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
            c_ops=[np.sqrt(gamma)*L],
            progress_bar=False
        )

        rho_pred = result.states[-1].full()

        error = np.linalg.norm(
            rho2 - rho_pred,
            ord="fro"
        )

        total_error += error

    return total_error

# -------------------------------------------------
# Initial Guess
# -------------------------------------------------

initial_params = np.ones(8)

print("Starting Optimization...")

result = minimize(
    loss_function,
    initial_params,
    method="Nelder-Mead",
    options={
        "maxiter": 500
    }
)

print("\nOptimization Finished")

print("\nBest Loss:")
print(result.fun)

print("\nLearned Diagonal L:")
print(result.x)