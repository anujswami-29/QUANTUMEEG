import numpy as np
import os

from scipy.optimize import minimize
from qutip import Qobj, mesolve

rho_folder = "../results/rho_matrices"

files = sorted(
    [f for f in os.listdir(rho_folder) if f.endswith(".npy")],
    key=lambda x: int(x.split("_")[1].split(".")[0])
)

max_pairs = 50
gamma = 1.0

# ---------------------------------
# Loss
# ---------------------------------

def loss_function(params):

    total_error = 0.0

    L_matrix = params.reshape(8, 8)

    L = Qobj(L_matrix)

    for i in range(max_pairs):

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

        total_error += np.linalg.norm(
            rho2-rho_pred,
            ord="fro"
        )

    return total_error

# ---------------------------------
# Initial Guess
# ---------------------------------

initial_L = np.eye(8)

initial_params = initial_L.flatten()

print("Starting Optimization")

result = minimize(
    loss_function,
    initial_params,
    method="Nelder-Mead",
    options={
        "maxiter": 200
    }
)

print("\nOptimization Finished")

print("\nBest Loss:")
print(result.fun)

print("\nLearned Full L:")

L_best = result.x.reshape(8,8)

print(L_best)

np.save(
    "learned_full_L.npy",
    L_best
)

print("\nSaved:")
print("learned_full_L.npy")