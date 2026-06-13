import mne
import numpy as np
import os

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

file_path = os.path.join(
    base_dir,
    "data",
    "chb01",
    "chb01_01.edf"
)

raw = mne.io.read_raw_edf(file_path, preload=True)

selected_channels = [
    "FP1-F7",
    "F7-T7",
    "T7-P7",
    "P7-O1",
    "FP2-F8",
    "F8-T8",
    "T8-P8-0",
    "P8-O2"
]

raw.pick(selected_channels)

X = raw.get_data()[:, 0:256]

X = X - X.mean(axis=1, keepdims=True)
X = X / X.std(axis=1, keepdims=True)

C = np.cov(X)

rho = C / np.trace(C)

# Purity
purity = np.trace(rho @ rho)

# Eigenvalues
eigvals = np.linalg.eigvalsh(rho)

# Numerical safety
eigvals = eigvals[eigvals > 1e-12]

# von Neumann entropy
entropy = -np.sum(eigvals * np.log2(eigvals))

print("Purity:")
print(float(purity))

print("\nEntropy:")
print(float(entropy))