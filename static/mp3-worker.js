// Encodes mono Float32 PCM to a 128 kbps MP3 off the main thread.
importScripts("/vendor/lamejs.js");

const BLOCK_SIZE = 1152;

self.addEventListener("message", ({ data: { samples, sampleRate } }) => {
  const encoder = new lamejs.Mp3Encoder(1, sampleRate, 128);
  const parts = [];

  for (let offset = 0; offset < samples.length; offset += BLOCK_SIZE) {
    const block = samples.subarray(offset, offset + BLOCK_SIZE);
    const pcm = new Int16Array(block.length);
    for (let i = 0; i < block.length; i += 1) {
      pcm[i] = Math.max(-1, Math.min(1, block[i])) * 32767;
    }
    const encoded = encoder.encodeBuffer(pcm);
    if (encoded.length) parts.push(encoded);
  }

  const tail = encoder.flush();
  if (tail.length) parts.push(tail);
  self.postMessage(new Blob(parts, { type: "audio/mpeg" }));
});
