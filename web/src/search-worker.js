// Runs in a background thread so the page stays responsive while the model loads and searches run.
//
// 1. Embeds the query with bge-small-en-v1.5 (the same model that embedded the papers), in the browser.
// 2. Scores every paper against it. Papers are stored as 1 bit per dimension (sign of each number), so the
//    score is sum_j q[j] * (bit_j ? +1 : -1). To make that fast we precompute, for each of the 48 bytes,
//    the score contribution of all 256 possible byte values: one table lookup per byte per paper.
import { pipeline, env } from "@huggingface/transformers";

env.allowLocalModels = false;

const QUERY_PREFIX = "Represent this sentence for searching relevant passages: ";
const DIM = 384;
const BYTES = DIM / 8;

let extractor = null;
let bits = null; // Uint8Array, n * 48
let n = 0;

async function init(base) {
  const [model, buf] = await Promise.all([
    pipeline("feature-extraction", "Xenova/bge-small-en-v1.5", {
      dtype: "q8",
      progress_callback: (p) => {
        if (p.status === "progress" && p.file?.endsWith(".onnx")) {
          postMessage({ type: "progress", text: `Downloading search model… ${Math.round(p.progress)}%` });
        }
      },
    }),
    fetch(`${base}data/search.bin`).then((r) => r.arrayBuffer()),
  ]);
  extractor = model;
  bits = new Uint8Array(buf);
  n = bits.length / BYTES;
  postMessage({ type: "ready", n });
}

async function search(query, k) {
  const out = await extractor(QUERY_PREFIX + query, { pooling: "cls", normalize: true });
  const q = out.data; // Float32Array(384)

  // lut[b * 256 + v] = contribution of byte position b holding value v
  const lut = new Float32Array(BYTES * 256);
  for (let b = 0; b < BYTES; b++) {
    for (let v = 0; v < 256; v++) {
      let s = 0;
      for (let bit = 0; bit < 8; bit++) {
        const w = q[b * 8 + bit];
        s += v & (128 >> bit) ? w : -w; // packbits stores the first dimension in the highest bit
      }
      lut[b * 256 + v] = s;
    }
  }

  // keep the top k with a simple sorted insertion buffer
  const topIdx = new Int32Array(k).fill(-1);
  const topScore = new Float32Array(k).fill(-Infinity);
  for (let i = 0, off = 0; i < n; i++, off += BYTES) {
    let s = 0;
    for (let b = 0; b < BYTES; b++) s += lut[(b << 8) | bits[off + b]];
    if (s > topScore[k - 1]) {
      let j = k - 1;
      while (j > 0 && topScore[j - 1] < s) {
        topScore[j] = topScore[j - 1];
        topIdx[j] = topIdx[j - 1];
        j--;
      }
      topScore[j] = s;
      topIdx[j] = i;
    }
  }
  return { idx: Array.from(topIdx), score: Array.from(topScore) };
}

onmessage = async (e) => {
  const msg = e.data;
  try {
    if (msg.type === "init") await init(msg.base);
    if (msg.type === "search") {
      const t = performance.now();
      const res = await search(msg.query, msg.k ?? 20);
      postMessage({ type: "results", ...res, ms: Math.round(performance.now() - t) });
    }
  } catch (err) {
    postMessage({ type: "error", text: String(err?.message || err) });
  }
};
