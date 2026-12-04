import { useRef, useState } from 'react';
import { convertAudioToWaveform } from './audio.js';
import { encodeAudio } from './encoder.js';
import { sendEncodedAudio } from './api.js';

function App() {
  const fileInput = useRef(null);
  const [file, setFile] = useState(null);
  const [waveform, setWaveform] = useState(null);
  const [encodedCodes, setEncodedCodes] = useState(null);
  const [transmissionResult, setTransmissionResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [status, setStatus] = useState('');
  const [error, setError] = useState('');
  const receiverResponse = transmissionResult?.receiver_response ?? transmissionResult;

  const handleFileChange = (event) => {
    const selectedFile = event.target.files?.[0] || null;
    setFile(selectedFile);
    setWaveform(null);
    setEncodedCodes(null);
    setTransmissionResult(null);
    setError('');
  };

  const handleProcess = async () => {
    if (!file) return;
    try {
      setLoading(true);
      setError('');
      setTransmissionResult(null);

      setStatus('Converting audio to mono 24 kHz…');
      const audioData = await convertAudioToWaveform(file);
      setWaveform(audioData);

      setStatus('Encoding in the browser…');
      const codes = await encodeAudio(audioData);
      setEncodedCodes(codes);

      setStatus('Sending encoded audio…');
      const result = await sendEncodedAudio(codes);
      setTransmissionResult(result);
      setStatus('');
    } catch (err) {
      console.error('Audio processing error:', err);
      setError(err.message || 'Audio processing failed.');
      setStatus('');
    } finally {
      setLoading(false);
    }
  };

  return (
    <main className="page">
      <header className="page-header">
        <h1>EnCodec Audio Transmission</h1>
      </header>

      <section className="panel upload-panel">
        <div className="panel-heading">
          <div>
            <h2>Choose an audio file</h2>
            <p>WAV, MP3, or another supported audio format</p>
          </div>
        </div>

        <button className="button button--file" onClick={() => fileInput.current?.click()} disabled={loading}>
          <span className="file-picker-icon" aria-hidden="true">＋</span>
          <span>{file ? 'Choose a different file' : 'Browse files'}</span>
        </button>
        <input
          ref={fileInput}
          className="hidden-input"
          type="file"
          accept="audio/*"
          onChange={handleFileChange}
        />

        {file && (
          <div className="selected-file">
            <div className="selected-file-info">
              <strong>{file.name}</strong>
              <span>{(file.size / 1024 / 1024).toFixed(2)} MB</span>
            </div>
            <button className="button button--text remove-file" onClick={() => {
              setFile(null);
              setWaveform(null);
              setEncodedCodes(null);
              setTransmissionResult(null);
              setError('');
              if (fileInput.current) fileInput.current.value = '';
            }}>Remove</button>
          </div>
        )}
      </section>

      <section className="panel process-panel">
        <div className="panel-heading">
          <div>
            <h2>Process and transmit</h2>
            <p>24 kHz mono · 6 kbps · 8 codebooks</p>
          </div>
        </div>

        <div className="button-row">
          <button className="button button--primary" onClick={handleProcess} disabled={!file || loading}>
            {loading ? 'Processing…' : 'Convert, encode, and send'}
          </button>
        </div>
        {status && <p className="status-message" role="status">{status}</p>}
        {error && <p className="error-message" role="alert">{error}</p>}
      </section>

      {waveform && (
        <section className="panel result-panel">
          <div className="panel-heading">
            <div>
              <h2>Audio converted</h2>
              <p>Mono Float32 waveform at 24,000 Hz</p>
            </div>
          </div>
          <div className="detail-grid">
            <div><span>Samples</span><strong>{waveform.length.toLocaleString()}</strong></div>
            <div><span>Duration</span><strong>{(waveform.length / 24000).toFixed(2)} sec</strong></div>
          </div>
        </section>
      )}

      {encodedCodes && (
        <section className="panel result-panel">
          <div className="panel-heading">
            <div>
              <h2>EnCodec output</h2>
              <p>Encoded in the browser</p>
            </div>
          </div>
          <div className="detail-grid">
            <div><span>Tensor shape</span><strong>{encodedCodes.dims.join(' × ')}</strong></div>
            <div><span>Data type</span><strong>{encodedCodes.type}</strong></div>
            <div><span>Codebooks</span><strong>{encodedCodes.dims[1]}</strong></div>
            <div><span>Audio frames</span><strong>{encodedCodes.dims[2]}</strong></div>
          </div>
        </section>
      )}

      {transmissionResult && (
        <section className="panel result-panel transmission-panel" aria-live="polite">
          <div className="panel-heading">
            <span className="step-number success-number">✓</span>
            <div>
              <h2>Transmission complete</h2>
              <p>{transmissionResult.message}</p>
            </div>
          </div>
          <div className="detail-grid">
            <div><span>Received codes</span><strong>{receiverResponse?.number_of_codes?.toLocaleString() ?? '—'}</strong></div>
            <div><span>Binary size</span><strong>{receiverResponse?.binary_size_bytes?.toLocaleString() ?? '—'} bytes</strong></div>
            <div><span>Output sample rate</span><strong>{receiverResponse?.output_sample_rate?.toLocaleString() ?? '—'} Hz</strong></div>
            <div><span>Decoded audio</span><strong>{receiverResponse?.output_file ?? '—'}</strong></div>
          </div>
        </section>
      )}

    </main>
  );
}

export default App;
