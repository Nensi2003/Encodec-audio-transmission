
import { FFmpeg } from '@ffmpeg/ffmpeg';
import { toBlobURL } from '@ffmpeg/util';

const ffmpeg = new FFmpeg();
let ffmpegLoaded = false;

ffmpeg.on('log', ({ message }) => {
  console.log('[FFmpeg]', message);
});

export async function loadFFmpeg() {
  if (ffmpegLoaded) return;

  const baseURL = `${window.location.origin}/ffmpeg`;

  const coreURL = await toBlobURL(
    `${baseURL}/ffmpeg-core.js`,
    'text/javascript'
  );

  const wasmURL = await toBlobURL(
    `${baseURL}/ffmpeg-core.wasm`,
    'application/wasm'
  );

  await ffmpeg.load({ coreURL, wasmURL });

  ffmpegLoaded = true;
}

export async function convertAudioToWaveform(file) {
  await loadFFmpeg();

  const inputName = 'input_audio';
  const outputName = 'output_audio.f32';

  await ffmpeg.writeFile(
    inputName,
    new Uint8Array(await file.arrayBuffer())
  );

  await ffmpeg.exec([
    '-i', inputName,
    '-vn',
    '-ac', '1',
    '-ar', '24000',
    '-f', 'f32le',
    outputName,
  ]);

  const outputData = await ffmpeg.readFile(outputName);

  return new Float32Array(
    outputData.buffer,
    outputData.byteOffset,
    outputData.byteLength / 4
  );
}
