
import torch
import numpy as np
from encodec import EncodecModel


class EncodecAudioDecoder:
    def __init__(self):
        # Load the official 24 kHz EnCodec model.
        self.model = EncodecModel.encodec_model_24khz()

        # We use 8 codebooks at 6 kbps.
        self.model.set_target_bandwidth(6.0)

        self.model.eval()

    def decode(self, codes: np.ndarray) -> np.ndarray:
        """
        Decode an EnCodec codes matrix into an audio waveform.

        Expected input shape: [1, 8, audio_frames]
        """

        if codes.ndim != 3 or codes.shape[0] != 1 or codes.shape[1] != 8:
            raise ValueError(
                f"Expected codes with shape [1, 8, N], got {codes.shape}"
            )

        # Convert received NumPy codes into a PyTorch tensor.
        codes_tensor = torch.from_numpy(codes.astype(np.int64))

        # EnCodec decoder expects a list of (codes, scale) tuples.
        # Scale is None for the 24 kHz model.
        encoded_frames = [(codes_tensor, None)]

        # Reconstruct the audio waveform.
        with torch.no_grad():
            reconstructed = self.model.decode(encoded_frames)

        # Convert [1, 1, samples] into a one-dimensional NumPy array.
        waveform = reconstructed.squeeze().cpu().numpy()

        return waveform
