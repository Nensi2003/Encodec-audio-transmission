
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.signal import resample_poly


# --------------------------------------------------
# 1. Define file paths
# --------------------------------------------------

BASE_DIR = Path(__file__).parent.parent
SAMPLES_DIR = BASE_DIR / "samples"

ORIGINAL_PATH = SAMPLES_DIR / "test_48k.wav"
RECONSTRUCTED_PATH = SAMPLES_DIR / "decoded_audio.wav"

PLOT_PATH = SAMPLES_DIR / "audio_comparison.png"


# --------------------------------------------------
# 2. Load both audio files
# --------------------------------------------------

original, original_sr = sf.read(
    ORIGINAL_PATH,
    dtype="float32"
)

reconstructed, reconstructed_sr = sf.read(
    RECONSTRUCTED_PATH,
    dtype="float32"
)

print("AUDIO INFORMATION")
print("-----------------")
print("Original sample rate:", original_sr)
print("Reconstructed sample rate:", reconstructed_sr)

print("Original samples:", len(original))
print("Reconstructed samples:", len(reconstructed))


# --------------------------------------------------
# 3. Convert both signals to mono if necessary
# --------------------------------------------------

if original.ndim == 2:
    original = original.mean(axis=1)

if reconstructed.ndim == 2:
    reconstructed = reconstructed.mean(axis=1)


# --------------------------------------------------
# 4. Resample original audio to match reconstructed
# --------------------------------------------------

if original_sr != reconstructed_sr:

    original = resample_poly(
        original,
        up=reconstructed_sr,
        down=original_sr
    ).astype(np.float32)

    print("\nOriginal audio resampled to:", reconstructed_sr)


# --------------------------------------------------
# 5. Align signal lengths
# --------------------------------------------------

# Verify that both recordings have the same duration.
original_duration = len(original) / reconstructed_sr
reconstructed_duration = len(reconstructed) / reconstructed_sr

if abs(original_duration - reconstructed_duration) > 0.05:
    raise ValueError(
        f"Audio duration mismatch! "
        f"Original: {original_duration:.2f}s, "
        f"Reconstructed: {reconstructed_duration:.2f}s. "
        "Make sure both files come from the same upload."
    )

# Align lengths only when the difference is negligible.
min_length = min(len(original), len(reconstructed))

original = original[:min_length]
reconstructed = reconstructed[:min_length]

print("\nCOMPARISON INFORMATION")
print("----------------------")
print("Comparison sample rate:", reconstructed_sr)
print("Comparison samples:", min_length)
print("Original duration:", min_length / reconstructed_sr)
print("Reconstructed duration:", len(reconstructed) / reconstructed_sr)


# --------------------------------------------------
# 6. Calculate audio quality metrics
# --------------------------------------------------

error = original - reconstructed

mse = np.mean(error ** 2)
mae = np.mean(np.abs(error))

signal_power = np.mean(original ** 2)
noise_power = np.mean(error ** 2)

if noise_power > 0:
    snr = 10 * np.log10(signal_power / noise_power)
else:
    snr = float("inf")

correlation = np.corrcoef(
    original,
    reconstructed
)[0, 1]


# --------------------------------------------------
# 7. Display results
# --------------------------------------------------

print("\nAUDIO QUALITY METRICS")
print("---------------------")
print(f"Mean Squared Error (MSE): {mse:.8f}")
print(f"Mean Absolute Error (MAE): {mae:.8f}")
print(f"Signal-to-Noise Ratio: {snr:.2f} dB")
print(f"Pearson Correlation: {correlation:.6f}")


# --------------------------------------------------
# 8. Plot original and reconstructed waveforms
# --------------------------------------------------

duration = min_length / reconstructed_sr

time = np.arange(min_length) / reconstructed_sr

plt.figure(figsize=(14, 9))

plt.subplot(3, 1, 1)
plt.plot(time, original)
plt.title("Original Audio")
plt.ylabel("Amplitude")
plt.xlim(0, duration)

plt.subplot(3, 1, 2)
plt.plot(time, reconstructed)
plt.title("Reconstructed Audio")
plt.ylabel("Amplitude")
plt.xlim(0, duration)

plt.subplot(3, 1, 3)
plt.plot(time, error)
plt.title("Difference Between Original and Reconstructed Audio")
plt.xlabel("Time (seconds)")
plt.ylabel("Error")
plt.xlim(0, duration)

plt.tight_layout()

plt.savefig(PLOT_PATH, dpi=150)

print("\nWaveform comparison saved to:")
print(PLOT_PATH)

plt.show()
