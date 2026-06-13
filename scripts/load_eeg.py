import mne

# Full path to your EDF file
file_path = r"C:\Users\anuj\OneDrive\Desktop\QuantumEEG\data\chb01\chb01_01.edf"

# Load EEG file
raw = mne.io.read_raw_edf(file_path, preload=True)

# Print basic information
print(raw)

print("\nChannels:\n")
print(raw.ch_names)

print("\nSampling Rate:")
print(raw.info["sfreq"])