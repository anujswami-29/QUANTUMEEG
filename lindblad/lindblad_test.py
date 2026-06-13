import numpy as np
from qutip import Qobj
from qutip import mesolve

# random density matrix test

rho = first EEG density matrix
rho = rho / np.trace(rho)

rho0 = Qobj(rho)

# simple jump operator

L = Qobj(np.diag([1,0,0,0,0,0,0,0]))

gamma = 0.1

times = [0,1]

result = mesolve(
    H=0*rho0,
    rho0=rho0,
    tlist=times,
    c_ops=[np.sqrt(gamma)*L]
)

rho_final = result.states[-1]

print(rho_final)