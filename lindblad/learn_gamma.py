import numpy as np

from qutip import Qobj
from qutip import mesolve

rho1 = np.load(
    "../results/rho_matrices/rho_0.npy"
)

rho2 = np.load(
    "../results/rho_matrices/rho_1.npy"
)

best_gamma = None
best_error = 1e9

for gamma in np.linspace(0.001, 1.0, 100):

    rho0 = Qobj(rho1)

    L = Qobj(
        np.diag([1,0,0,0,0,0,0,0])
    )

    result = mesolve(
        H=0*rho0,
        rho0=rho0,
        tlist=[0,1],
        c_ops=[np.sqrt(gamma)*L]
    )

    rho_pred = result.states[-1].full()

    error = np.linalg.norm(
        rho2-rho_pred,
        ord='fro'
    )

    if error < best_error:
        best_error = error
        best_gamma = gamma

print("Best Gamma:", best_gamma)
print("Best Error:", best_error)