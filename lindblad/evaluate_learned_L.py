import numpy as np
import os

from qutip import Qobj, mesolve

# ==========================
# Load rho files
# ==========================

rho_folder = "../results/rho_matrices"

files = sorted(
    [f for f in os.listdir(rho_folder) if f.endswith(".npy")],
    key=lambda x: int(x.split("_")[1].split(".")[0])
)

# ==========================
# TEST SET
# ==========================

start_pair = 500
end_pair = 1000

# ==========================
# Learned L
# ==========================

learned_params = [
    -1.16154359,
     3.43249925,
     2.53808661,
     1.83814687,
    -2.33371816,
    -0.10602797,
     1.45119416,
     0.99996544
]

L_learned = Qobj(
    np.diag(learned_params)
)

# ==========================
# Fixed L
# ==========================

L_fixed = Qobj(
    np.diag([1,0,0,0,0,0,0,0])
)

gamma = 1.0

baseline_error = 0.0
fixed_error = 0.0
learned_error = 0.0

# ==========================
# Evaluation Loop
# ==========================

for i in range(start_pair, end_pair):

    rho1 = np.load(
        os.path.join(rho_folder, files[i])
    )

    rho2 = np.load(
        os.path.join(rho_folder, files[i+1])
    )

    # ------------------
    # Baseline
    # ------------------

    baseline_error += np.linalg.norm(
        rho2 - rho1,
        ord="fro"
    )

    rho0 = Qobj(rho1)

    # ------------------
    # Fixed Lindblad
    # ------------------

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

    # ------------------
    # Learned Lindblad
    # ------------------

    result_learned = mesolve(
        H=0*rho0,
        rho0=rho0,
        tlist=[0,1],
        c_ops=[np.sqrt(gamma)*L_learned]
    )

    rho_learned = result_learned.states[-1].full()

    learned_error += np.linalg.norm(
        rho2 - rho_learned,
        ord="fro"
    )

# ==========================
# Results
# ==========================

print("\n======================")
print("TEST RESULTS")
print("======================")

print("\nBaseline Test Error:")
print(baseline_error)

print("\nFixed-L Test Error:")
print(fixed_error)

print("\nLearned-L Test Error:")
print(learned_error)