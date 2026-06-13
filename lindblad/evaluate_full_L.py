import numpy as np
import os

from qutip import Qobj, mesolve

# =====================================
# Load rho matrices
# =====================================

rho_folder = "../results/rho_matrices"

files = sorted(
    [f for f in os.listdir(rho_folder) if f.endswith(".npy")],
    key=lambda x: int(x.split("_")[1].split(".")[0])
)

# =====================================
# Test Set
# =====================================

start_pair = 500
end_pair = 1000

gamma = 1.0

# =====================================
# Fixed L
# =====================================

L_fixed = Qobj(
    np.diag([1,0,0,0,0,0,0,0])
)

# =====================================
# Learned Diagonal L
# =====================================

diag_params = [
    -1.16154359,
     3.43249925,
     2.53808661,
     1.83814687,
    -2.33371816,
    -0.10602797,
     1.45119416,
     0.99996544
]

L_diag = Qobj(
    np.diag(diag_params)
)

# =====================================
# Learned Full L
# =====================================

L_full = Qobj(
    np.load("learned_full_L.npy")
)

# =====================================
# Errors
# =====================================

baseline_error = 0.0
fixed_error = 0.0
diag_error = 0.0
full_error = 0.0

# =====================================
# Evaluation
# =====================================

for i in range(start_pair, end_pair):

    rho1 = np.load(
        os.path.join(rho_folder, files[i])
    )

    rho2 = np.load(
        os.path.join(rho_folder, files[i+1])
    )

    # -------------------------
    # Baseline
    # -------------------------

    baseline_error += np.linalg.norm(
        rho2 - rho1,
        ord="fro"
    )

    rho0 = Qobj(rho1)

    # -------------------------
    # Fixed L
    # -------------------------

    result_fixed = mesolve(
        H=0*rho0,
        rho0=rho0,
        tlist=[0,1],
        c_ops=[np.sqrt(gamma)*L_fixed]
    )

    rho_fixed = result_fixed.states[-1].full()

    fixed_error += np.linalg.norm(
        rho2 - rho_fixed,
        ord="fro"
    )

    # -------------------------
    # Diagonal L
    # -------------------------

    result_diag = mesolve(
        H=0*rho0,
        rho0=rho0,
        tlist=[0,1],
        c_ops=[np.sqrt(gamma)*L_diag]
    )

    rho_diag = result_diag.states[-1].full()

    diag_error += np.linalg.norm(
        rho2 - rho_diag,
        ord="fro"
    )

    # -------------------------
    # Full L
    # -------------------------

    result_full = mesolve(
        H=0*rho0,
        rho0=rho0,
        tlist=[0,1],
        c_ops=[np.sqrt(gamma)*L_full]
    )

    rho_full = result_full.states[-1].full()

    full_error += np.linalg.norm(
        rho2 - rho_full,
        ord="fro"
    )

# =====================================
# Results
# =====================================

print("\n==========================")
print("TEST RESULTS")
print("==========================")

print("\nBaseline:")
print(baseline_error)

print("\nFixed Lindblad:")
print(fixed_error)

print("\nDiagonal Learned Lindblad:")
print(diag_error)

print("\nFull Learned Lindblad:")
print(full_error)

print("\n==========================")