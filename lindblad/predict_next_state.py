import numpy as np

from qutip import Qobj
from qutip import mesolve

rho1 = np.load(
    "../results/rho_matrices/rho_0.npy"
)

rho2 = np.load(
    "../results/rho_matrices/rho_1.npy"
)

rho0 = Qobj(rho1)

L = Qobj(
    np.diag(
        [1,0,0,0,0,0,0,0]
    )
)

gamma = 0.1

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

print("Prediction Error:")
print(error)