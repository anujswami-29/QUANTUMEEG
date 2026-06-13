import mne
import numpy as np
import os

# Project root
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

# First 1-second window
X = raw.get_data()[:, 0:256]

# Remove mean
X = X - X.mean(axis=1, keepdims=True)

# Standardize
X = X / X.std(axis=1, keepdims=True)

# Covariance matrix
C = np.cov(X)

# Density matrix
rho = C / np.trace(C)

print("Density Matrix Shape:")
print(rho.shape)

print("\nTrace:")
print(np.trace(rho))

eigvals = np.linalg.eigvals(rho)

print("\nEigenvalues:")
print(eigvals)

print("\nMinimum Eigenvalue:")
print(np.min(eigvals))