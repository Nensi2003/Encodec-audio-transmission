
import httpx

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware


app = FastAPI(title="EnCodec Sender API")


RECEIVER_URL = "http://127.0.0.1:8001/api/encoded-audio"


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
        "message": "EnCodec Sender API is running"
    }


@app.post("/api/encoded-audio")
async def forward_encoded_audio(
    metadata: str = Form(...),
    codes_file: UploadFile = File(...)
):
    try:
        binary_data = await codes_file.read()

        if not binary_data:
            raise HTTPException(
                status_code=400,
                detail="Encoded audio file is empty"
            )

        async with httpx.AsyncClient(timeout=120.0) as client:

            response = await client.post(
                RECEIVER_URL,

                data={
                    "metadata": metadata
                },

                files={
                    "codes_file": (
                        codes_file.filename or "encoded_codes.bin",
                        binary_data,
                        "application/octet-stream"
                    )
                }
            )

        if response.is_error:
            try:
                error_data = response.json()
                detail = error_data.get(
                    "detail",
                    "Backend B rejected the encoded audio"
                )
            except ValueError:
                detail = "Backend B returned an invalid response"

            raise HTTPException(
                status_code=response.status_code,
                detail=detail
            )

        receiver_result = response.json()

        print("\nAudio forwarded successfully to Backend B.")
        print("Backend B response:", receiver_result)

        return {
            "message": "Audio successfully transmitted from Backend A to Backend B",
            "sender": "Backend A",
            "receiver": "Backend B",
            "receiver_response": receiver_result
        }

    except httpx.RequestError as error:
        print("Could not connect to Backend B:", error)

        raise HTTPException(
            status_code=502,
            detail="Could not connect to Backend B"
        )
