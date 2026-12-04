
import * as ort from 'onnxruntime-web';

let session = null;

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

export async function encodeAudio(waveform) {

  if (!(waveform instanceof Float32Array)) {
    throw new Error('Expected audio waveform as Float32Array.');
  }

  if (waveform.length === 0) {
    throw new Error('Audio waveform is empty.');
  }

  const encoderSession = await loadEncoder();


  const inputTensor = new ort.Tensor(
    'float32',
    waveform,
    [1, 1, waveform.length]
  );

  const inputName = encoderSession.inputNames[0];
  const outputName = encoderSession.outputNames[0];

  const results = await encoderSession.run({
    [inputName]: inputTensor,
  });

  const encodedCodes = results[outputName];

  console.log('Audio encoding completed!');
  console.log('Encoded shape:', encodedCodes.dims);
  console.log('Encoded data type:', encodedCodes.type);
  console.log('Number of encoded values:', encodedCodes.data.length);

  return encodedCodes;
}
