
import * as ort from 'onnxruntime-web';

// Store the ONNX inference session.
// We only need to load the model once.
let session = null;

// Load the EnCodec ONNX model.
export async function loadEncoder() {
  if (session) {
    return session;
  }

  const loadedSession = await ort.InferenceSession.create(
    '/models/encodec_encoder.onnx',
    {
      executionProviders: ['wasm'],
    }
  );

  session = loadedSession;

  console.log('EnCodec ONNX model loaded successfully!');
  console.log('Input names:', session.inputNames);
  console.log('Output names:', session.outputNames);

  return session;
}

// Encode a preprocessed audio waveform.
export async function encodeAudio(waveform) {

  // 1. Validate the input.
  if (!(waveform instanceof Float32Array)) {
    throw new Error('Expected audio waveform as Float32Array.');
  }

  if (waveform.length === 0) {
    throw new Error('Audio waveform is empty.');
  }

  // 2. Load the model if it hasn't been loaded already.
  const encoderSession = await loadEncoder();

  // 3. Convert the waveform into an ONNX tensor.
  // Expected dimensions: [Batch, Channels, Samples]
  const inputTensor = new ort.Tensor(
    'float32',
    waveform,
    [1, 1, waveform.length]
  );

  // 4. Run the EnCodec encoder.
  const inputName = encoderSession.inputNames[0];
  const outputName = encoderSession.outputNames[0];

  const results = await encoderSession.run({
    [inputName]: inputTensor,
  });

  // 5. Retrieve the encoded audio codes.
  const encodedCodes = results[outputName];

  console.log('Audio encoding completed!');
  console.log('Encoded shape:', encodedCodes.dims);
  console.log('Encoded data type:', encodedCodes.type);
  console.log('Number of encoded values:', encodedCodes.data.length);

  // Return the complete ONNX output tensor.
  return encodedCodes;
}
