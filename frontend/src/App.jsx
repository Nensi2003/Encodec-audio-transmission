import { useState } from 'react';
import { convertAudioToWaveform } from './audio.js';
import { encodeAudio } from './encoder.js';

import { sendEncodedAudio } from './api.js';


// function downloadFile(data, filename, type) {
//   const blob = new Blob([data], { type });
//   const url = URL.createObjectURL(blob);

//   const link = document.createElement('a');
//   link.href = url;
//   link.download = filename;
//   link.click();

//   URL.revokeObjectURL(url);
// }


function App() {
  const [file, setFile] = useState(null);
const [waveform, setWaveform] = useState(null);
const [loading, setLoading] = useState(false);
const [error, setError] = useState('');

const [encodedCodes, setEncodedCodes] = useState(null);

const [transmissionResult, setTransmissionResult] = useState(null);

  const handleFileChange = (event) => {
  const selectedFile = event.target.files[0];

  setFile(selectedFile || null);
  setWaveform(null);
  setEncodedCodes(null);
  setError('');
};

  const handleLoadModel = async () => {
  try {
    setLoading(true);
    setError('');

    await loadEncoder();

    alert('EnCodec model loaded successfully!');
  } catch (err) {
    console.error(err);
    setError(err.message || 'Could not load the ONNX model.');
  } finally {
    setLoading(false);
  }
};



  
const handleConvert = async () => {
  if (!file) return;

  try {
    setLoading(true);
    setError('');

    // STEP 1: Preprocess the uploaded audio.
    console.log('Starting audio preprocessing...');

    const audioData = await convertAudioToWaveform(file);

    setWaveform(audioData);

    console.log('Audio preprocessing completed.');
    console.log('Waveform samples:', audioData.length);
    console.log('Duration:', audioData.length / 24000, 'seconds');

    // STEP 2: Encode the waveform using EnCodec ONNX.
    console.log('Starting EnCodec encoding...');

    const codes = await encodeAudio(audioData);

    setEncodedCodes(codes);

    // Send the encoded representation to FastAPI.
const result = await sendEncodedAudio(codes);

setTransmissionResult(result);


// Save the exact waveform used by the browser encoder.
// downloadFile(
//   audioData,
//   'browser_waveform.f32',
//   'application/octet-stream'
// );

// Save the encoded codes and their dimensions.

// const codesJSON = JSON.stringify({
//   dims: codes.dims,
//   type: codes.type,
//   data: Array.from(codes.data, value => Number(value)),
// });


// downloadFile(
//   codesJSON,
//   'browser_codes.json',
//   'application/json'
// );


    console.log('EnCodec encoding completed!');
    console.log('Encoded shape:', codes.dims);
    console.log('Encoded data type:', codes.type);
    console.log('Encoded values:', codes.data.length);

  } catch (err) {
    console.error('Processing error:', err);
    setError(err.message || 'Audio processing failed.');
  } finally {
    setLoading(false);
  }
};


  return (
    <main style={{ padding: '40px', maxWidth: '700px', margin: 'auto' }}>
      <h1>EnCodec Audio Transmission</h1>

      <h2>1. Upload audio</h2>

      <input
        type="file"
        accept="audio/*"
        onChange={handleFileChange}
      />

      {file && (
        <p>Selected file: {file.name}</p>
      )}

      <h2>2. Convert audio</h2>

      <button onClick={handleConvert} disabled={!file || loading}>
  {loading ? 'Processing audio...' : 'Preprocess and Encode Audio'}
</button>

      <button onClick={handleLoadModel} disabled={loading}>
  Load EnCodec Model
</button>





      {error && (
        <p style={{ color: 'red' }}>{error}</p>
      )}

      {encodedCodes && (
  <section>
    <h2>4. EnCodec Encoding Successful!</h2>

    <p>Output shape: {encodedCodes.dims.join(' × ')}</p>
    <p>Data type: {encodedCodes.type}</p>
    <p>Total encoded values: {encodedCodes.data.length}</p>
    <p>Codebooks: {encodedCodes.dims[1]}</p>
    <p>Audio frames: {encodedCodes.dims[2]}</p>

    <p>
      Encoding completed successfully in the browser.
    </p>
  </section>
)}

{transmissionResult && transmissionResult.receiver_response && (
  <div>
    <h3>Transmission successful!</h3>
    <p>{transmissionResult.message}</p>
    <p>Sender: {transmissionResult.sender}</p>
    <p>Receiver: {transmissionResult.receiver}</p>
    <p>Received codes: {transmissionResult.receiver_response.number_of_codes}</p>
    <p>Binary size: {transmissionResult.receiver_response.binary_size_bytes} bytes</p>
    <p>Tensor shape: {transmissionResult.receiver_response.encoded_shape.join(' × ')}</p>
    <p>Decoded file: {transmissionResult.receiver_response.output_file}</p>
    <p>Duration: {transmissionResult.receiver_response.duration_seconds} seconds</p>
  </div>
)}
    </main>
  );
}

export default App;