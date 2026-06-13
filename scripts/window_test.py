import mne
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

data = raw.get_data()

# First second = 256 samples
window = data[:, 0:256]

print("Window shape:")
print(window.shape)