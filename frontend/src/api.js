
const API_URL = 'http://127.0.0.1:8000';

/**
 * Converts EnCodec codes into a little-endian uint16 binary buffer.
 */
function serializeCodes(encodedCodes) {
  const values = encodedCodes.data;
  const dimensions = encodedCodes.dims;

  const buffer = new ArrayBuffer(values.length * 2);
  const view = new DataView(buffer);

  for (let i = 0; i < values.length; i++) {
    const code = Number(values[i]);

    if (!Number.isInteger(code) || code < 0 || code >= 1024) {
      throw new Error(`Invalid EnCodec code at index ${i}: ${code}`);
    }

    // Explicitly write each value as little-endian uint16.
    view.setUint16(i * 2, code, true);
  }

  return {
    buffer,
    dimensions,
  };
}

/**
 * Sends encoded EnCodec data to the FastAPI backend.
 */
export async function sendEncodedAudio(encodedCodes) {
  if (!encodedCodes || !encodedCodes.data || !encodedCodes.dims) {
    throw new Error('Invalid encoded audio data.');
  }

  const { buffer, dimensions } = serializeCodes(encodedCodes);

  const metadata = {
    model: 'encodec_24khz',
    sample_rate: 24000,
    bandwidth: 6.0,
    shape: dimensions,
    dtype: 'uint16',
  };

  const formData = new FormData();

  formData.append('metadata', JSON.stringify(metadata));

  formData.append(
    'codes_file',
    new Blob([buffer], { type: 'application/octet-stream' }),
    'encoded_codes.bin'
  );

  console.log('Sending encoded audio to FastAPI...');
  console.log('Tensor dimensions:', dimensions);
  console.log('Binary size:', buffer.byteLength, 'bytes');

  const response = await fetch(`${API_URL}/api/encoded-audio`, {
    method: 'POST',
    body: formData,
  });

  const result = await response.json();

  if (!response.ok) {
    throw new Error(result.detail || 'Failed to transmit encoded audio.');
  }

  console.log('Backend response:', result);

  return result;
}
