
import torch
import torch.nn as nn
from encodec import EncodecModel
from pathlib import Path

torch.backends.mkldnn.enabled = False


class EncodecBrowserEncoder(nn.Module):
    """
    Browser-side EnCodec encoder.

    Input:
        waveform: [B, 1, audio_samples], Float32

    Output:
        codes: [B, 8, T], Int64
    """

    def __init__(self, encodec_model):
        super().__init__()

        self.encoder = encodec_model.encoder

        self.quantizer_layers = nn.ModuleList(
            list(encodec_model.quantizer.vq.layers[:8])
        )

    def forward(self, waveform):
        residual = self.encoder(waveform)

        all_indices = []

        for layer in self.quantizer_layers:
            indices = layer.encode(residual)

            quantized = layer.decode(indices)

            residual = residual - quantized

            all_indices.append(indices)

        codes = torch.stack(all_indices, dim=1)

        return codes


def main():
    print("Loading official EnCodec 24 kHz model...")

    model = EncodecModel.encodec_model_24khz()
    model.set_target_bandwidth(6.0)
    model.eval()

    wrapper = EncodecBrowserEncoder(model)
    wrapper.eval()

    # One second of mono audio at 24 kHz.
    example_waveform = torch.randn(1, 1, 24000)

    output_path = Path(__file__).parent / "encodec_encoder.onnx"

    print("Exporting encoder and quantizer to ONNX...")

    with torch.no_grad():
        torch.onnx.export(
    wrapper,
    (example_waveform,),
    str(output_path),
    input_names=["waveform"],
    output_names=["codes"],
    dynamic_axes={
        "waveform": {
            2: "audio_samples"
        },
        "codes": {
            2: "audio_frames"
        },
    },
    opset_version=18,
    dynamo=False,
)

    print("Checking exported ONNX model...")

    import onnx

    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)

    print("ONNX export and structural validation successful!")
    print("Saved to:", output_path)


if __name__ == "__main__":
    main()
