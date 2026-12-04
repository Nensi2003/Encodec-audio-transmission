
import torch
import numpy as np
from encodec import EncodecModel


class EncodecAudioDecoder:
    def __init__(self):
        self.model = EncodecModel.encodec_model_24khz()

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


        codes_tensor = torch.from_numpy(codes.astype(np.int64))
       
        encoded_frames = [(codes_tensor, None)]
        
        with torch.no_grad():
            reconstructed = self.model.decode(encoded_frames)

        waveform = reconstructed.squeeze().cpu().numpy()

        return waveform
