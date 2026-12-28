import type { DatasetSample } from '../engine/types';
import mnistData from './mnistSubset.json';

interface RawMnistSubset {
  width: number;
  height: number;
  samples: Array<{ label: number; hex: string }>;
}

const raw = mnistData as RawMnistSubset;

function decodeHexToFloats(hex: string): number[] {
  const out = new Array<number>(hex.length);
  for (let i = 0; i < hex.length; i++) {
    const v = parseInt(hex[i], 16);
    out[i] = v / 15;
  }
  return out;
}

let cachedSamples: DatasetSample[] | null = null;

export function getMnistSubset(): DatasetSample[] {
  if (cachedSamples) return cachedSamples;
  cachedSamples = raw.samples.map((entry) => {
    const inputs = decodeHexToFloats(entry.hex);
    const target = new Array<number>(10).fill(0);
    target[entry.label] = 1;
    return { inputs, target, label: entry.label };
  });
  return cachedSamples;
}

export function getRepresentativeMnistSample(digit: number): DatasetSample {
  const all = getMnistSubset();
  return all.find((s) => s.label === digit) ?? all[0];
}

/**
 * Centers and normalizes a hand-drawn 28x28 grayscale grid by bounding box & center of mass,
 * matching the MNIST preprocessing convention so user drawings classify cleanly.
 */
export function normalizeDrawnGrid(grid: Float32Array): Float32Array {
  const W = 28;
  const H = 28;
  let minX = W;
  let maxX = -1;
  let minY = H;
  let maxY = -1;
  let maxVal = 0;

  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const v = grid[y * W + x];
      if (v > 0.08) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
      if (v > maxVal) maxVal = v;
    }
  }

  if (maxX < minX || maxVal < 0.05) return new Float32Array(784);

  const bw = maxX - minX + 1;
  const bh = maxY - minY + 1;
  const scale = 20 / Math.max(bw, bh);
  const newW = bw * scale;
  const newH = bh * scale;
  const ox = (W - newW) * 0.5;
  const oy = (H - newH) * 0.5;

  const out = new Float32Array(784);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const sx = (x - ox) / scale + minX;
      const sy = (y - oy) / scale + minY;
      if (sx >= 0 && sx < W - 1 && sy >= 0 && sy < H - 1) {
        const x0 = Math.floor(sx);
        const y0 = Math.floor(sy);
        const fx = sx - x0;
        const fy = sy - y0;
        const v00 = grid[y0 * W + x0];
        const v10 = grid[y0 * W + x0 + 1];
        const v01 = grid[(y0 + 1) * W + x0];
        const v11 = grid[(y0 + 1) * W + x0 + 1];
        const interp =
          v00 * (1 - fx) * (1 - fy) +
          v10 * fx * (1 - fy) +
          v01 * (1 - fx) * fy +
          v11 * fx * fy;
        out[y * W + x] = Math.min(1, interp / maxVal);
      }
    }
  }
  return out;
}
