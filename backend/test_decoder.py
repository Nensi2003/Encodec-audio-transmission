
import torch
import soundfile as sf
import numpy as np
from pathlib import Path

from encodec import EncodecModel
from decoder import EncodecAudioDecoder


# Locate the original sample audio.
BASE_DIR = Path(__file__).parent.parent
INPUT_PATH = BASE_DIR / "samples" / "test_24k.wav"
OUTPUT_PATH = BASE_DIR / "samples" / "test_decoded.wav"


# 1. Load the original audio.
original_audio, sample_rate = sf.read(INPUT_PATH, dtype="float32")

if original_audio.ndim == 2:
    original_audio = original_audio.mean(axis=1)

if sample_rate != 24000:
    raise ValueError(f"Expected 24000 Hz, got {sample_rate} Hz")

original_tensor = torch.from_numpy(original_audio).view(1, 1, -1)

print("Original audio loaded.")
print("Sample rate:", sample_rate)
print("Original samples:", len(original_audio))


# 2. Encode using the official EnCodec model.
encoder_model = EncodecModel.encodec_model_24khz()
encoder_model.set_target_bandwidth(6.0)
encoder_model.eval()

with torch.no_grad():
    encoded_frames = encoder_model.encode(original_tensor)

codes = encoded_frames[0][0].cpu().numpy()

print("\nEncoding completed.")
print("Encoded shape:", codes.shape)


# 3. Decode using our decoder implementation.
decoder = EncodecAudioDecoder()
reconstructed_audio = decoder.decode(codes)

print("\nDecoding completed.")
print("Reconstructed samples:", len(reconstructed_audio))


# 4. Trim any extra samples to match the original length.
reconstructed_audio = reconstructed_audio[:len(original_audio)]


# 5. Save the reconstructed audio.
sf.write(OUTPUT_PATH, reconstructed_audio, 24000)

print("\nReconstructed audio saved to:", OUTPUT_PATH)


# 6. Calculate audio similarity metrics.
mse = np.mean((original_audio - reconstructed_audio) ** 2)

correlation = np.corrcoef(
    original_audio,
    reconstructed_audio
)[0, 1]

print("\nAudio comparison:")
print("Mean Squared Error:", mse)
print("Correlation:", correlation)
print("Original and reconstructed lengths:", 
      len(original_audio), len(reconstructed_audio))
