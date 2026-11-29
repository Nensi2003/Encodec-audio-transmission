
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from decoder import EncodecAudioDecoder


app = FastAPI(title="EnCodec Audio Transmission API")


# Initialize the decoder once when the backend starts.
audio_decoder = EncodecAudioDecoder()


# Define the directory where reconstructed audio will be saved.
BASE_DIR = Path(__file__).parent.parent
OUTPUT_DIR = BASE_DIR / "samples"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Allow the React development server to communicate with FastAPI.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {
        "message": "EnCodec Audio Transmission API is running"
    }


@app.post("/api/encoded-audio")
async def receive_encoded_audio(
    metadata: str = Form(...),
    codes_file: UploadFile = File(...)
):
    try:
        # 1. Read and validate metadata.
        info = json.loads(metadata)

        expected_keys = [
            "model",
            "sample_rate",
            "bandwidth",
            "shape",
            "dtype"
        ]

        for key in expected_keys:
            if key not in info:
                raise HTTPException(
                    status_code=400,
                    detail=f"Missing metadata field: {key}"
                )

        if info["model"] != "encodec_24khz":
            raise HTTPException(
                status_code=400,
                detail="Unsupported EnCodec model"
            )

        if info["sample_rate"] != 24000:
            raise HTTPException(
                status_code=400,
                detail="Expected a 24000 Hz sample rate"
            )

        if info["bandwidth"] != 6.0:
            raise HTTPException(
                status_code=400,
                detail="Expected 6 kbps bandwidth"
            )

        if info["dtype"] != "uint16":
            raise HTTPException(
                status_code=400,
                detail="Expected uint16 encoded data"
            )

        shape = info["shape"]

        if (
            not isinstance(shape, list)
            or len(shape) != 3
            or shape[0] != 1
            or shape[1] != 8
            or not isinstance(shape[2], int)
            or shape[2] <= 0
        ):
            raise HTTPException(
                status_code=400,
                detail="Invalid encoded tensor dimensions"
            )

        # 2. Read the binary codes.
        binary_data = await codes_file.read()

        expected_values = int(np.prod(shape))
        expected_bytes = expected_values * 2

        if len(binary_data) != expected_bytes:
            raise HTTPException(
                status_code=400,
                detail="Binary data size does not match metadata"
            )

        # Interpret the received data as little-endian uint16.
        codes = np.frombuffer(
            binary_data,
            dtype="<u2"
        ).reshape(shape)

        # Validate EnCodec codebook indices.
        if np.any(codes >= 1024):
            raise HTTPException(
                status_code=400,
                detail="Encoded codes contain invalid values"
            )

        print("\nEncoded audio received successfully.")
        print("Received tensor shape:", codes.shape)

        # 3. Decode the received EnCodec codes.
        reconstructed_audio = audio_decoder.decode(codes)

        print("Audio decoding completed.")
        print("Reconstructed samples:", len(reconstructed_audio))

        # 4. Resample from 24,000 Hz to 22,050 Hz.
        reconstructed_audio = resample_poly(
            reconstructed_audio,
            up=147,
            down=160
        )

        output_sample_rate = 22050

        # 5. Save the reconstructed audio as a WAV file.
        output_path = OUTPUT_DIR / "decoded_audio.wav"

        sf.write(
            output_path,
            reconstructed_audio,
            output_sample_rate,
            subtype="PCM_16"
        )

        duration = len(reconstructed_audio) / output_sample_rate

        print("Reconstructed audio saved:", output_path)
        print("Output sample rate:", output_sample_rate)
        print("Audio duration:", duration, "seconds")

        # 6. Return transmission and reconstruction information.
        return {
            "message": "Audio received, decoded and saved successfully",
            "model": info["model"],
            "bandwidth": info["bandwidth"],
            "encoded_shape": list(codes.shape),
            "number_of_codes": int(codes.size),
            "binary_size_bytes": len(binary_data),
            "output_file": output_path.name,
            "output_sample_rate": output_sample_rate,
            "output_samples": len(reconstructed_audio),
            "duration_seconds": round(duration, 3)
        }

    except json.JSONDecodeError:
        raise HTTPException(
            status_code=400,
            detail="Invalid metadata JSON"
        )
