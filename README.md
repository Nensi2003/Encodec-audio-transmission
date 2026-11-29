EnCodec Audio Transmission and Reconstruction

1. Project Overview

This project implements an audio transmission system using Meta's EnCodec neural audio codec.

Users can upload an audio file through a React frontend. The audio is converted into a waveform, encoded using EnCodec in the browser, and transmitted through two separate Python backend services.

The receiving backend decodes the transmitted EnCodec codes and saves the reconstructed audio as a WAV file.

The project demonstrates audio encoding, binary data transmission, server-to-server communication, decoding, and audio reconstruction validation.

2. System Architecture

The application consists of three main components:

Frontend (React): Allows users to upload audio, preprocess it, encode it using the ONNX version of EnCodec, and transmit the encoded data.

Backend A – Sender (FastAPI): Receives the encoded audio and forwards it to the receiving backend using HTTP.

Backend B – Receiver (FastAPI): Receives the encoded data, decodes it using the Python EnCodec implementation, and saves the reconstructed audio.


3. Running the Application 

Terminal 1 – Backend B (Receiver)

cd backend
source venv/bin/activate
uvicorn main:app --reload --port 8001


Terminal 2 – Backend A (Sender)

cd backend_sender
source ../backend/venv/bin/activate
uvicorn main:app --reload --port 8000


Terminal 3 – Frontend

cd frontend
npm run dev

4. API Documentation 

Backend A: http://127.0.0.1:8000/docs

Backend B: http://127.0.0.1:8001/docs


5. Audio Reconstruction Validation 

The original and reconstructed audio files are compared using the following metrics:

Mean Squared Error (MSE)

Mean Absolute Error (MAE)

Signal-to-Noise Ratio (SNR)

Pearson Correlation Coefficient

