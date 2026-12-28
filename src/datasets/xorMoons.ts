import type { DatasetSample } from '../engine/types';
import { createRng, gaussian } from '../engine/core/matrix';

export function generateXOR(count = 160, noise = 0.14, seed = 42): DatasetSample[] {
  const rng = createRng(seed);
  const samples: DatasetSample[] = [];
  for (let i = 0; i < count; i++) {
    const q = i % 4;
    const bx = q === 0 || q === 2 ? 0.52 : -0.52;
    const by = q === 0 || q === 1 ? 0.52 : -0.52;
    const x = Math.max(-1, Math.min(1, bx + gaussian(rng) * noise));
    const y = Math.max(-1, Math.min(1, by + gaussian(rng) * noise));
    const label = (bx > 0) !== (by > 0) ? 1 : 0;
    samples.push({ inputs: [x, y], target: [label], label });
  }
  return samples;
}

export function generateTwoMoons(count = 160, noise = 0.09, seed = 123): DatasetSample[] {
  const rng = createRng(seed);
  const half = Math.floor(count / 2);
  const samples: DatasetSample[] = [];
  for (let i = 0; i < half; i++) {
    const theta = (i / Math.max(1, half - 1)) * Math.PI;
    const x0 = Math.cos(theta) - 0.35 + gaussian(rng) * noise;
    const y0 = Math.sin(theta) - 0.25 + gaussian(rng) * noise;
    samples.push({
      inputs: [Math.max(-1, Math.min(1, x0 * 0.7)), Math.max(-1, Math.min(1, y0 * 0.75))],
      target: [0],
      label: 0,
    });

    const x1 = 1 - Math.cos(theta) - 0.65 + gaussian(rng) * noise;
    const y1 = 0.35 - Math.sin(theta) + gaussian(rng) * noise;
    samples.push({
      inputs: [Math.max(-1, Math.min(1, x1 * 0.7)), Math.max(-1, Math.min(1, y1 * 0.75))],
      target: [1],
      label: 1,
    });
  }
  return samples;
}

export function generateSpiral(count = 180, noise = 0.045, seed = 777): DatasetSample[] {
  const rng = createRng(seed);
  const half = Math.floor(count / 2);
  const samples: DatasetSample[] = [];
  for (let i = 0; i < half; i++) {
    const r = (i / half) * 0.88 + 0.06;
    const t = (1.75 * i) / half * 2 * Math.PI;
    const x0 = r * Math.sin(t) + gaussian(rng) * noise;
    const y0 = r * Math.cos(t) + gaussian(rng) * noise;
    samples.push({
      inputs: [Math.max(-1, Math.min(1, x0)), Math.max(-1, Math.min(1, y0))],
      target: [0],
      label: 0,
    });

    const x1 = r * Math.sin(t + Math.PI) + gaussian(rng) * noise;
    const y1 = r * Math.cos(t + Math.PI) + gaussian(rng) * noise;
    samples.push({
      inputs: [Math.max(-1, Math.min(1, x1)), Math.max(-1, Math.min(1, y1))],
      target: [1],
      label: 1,
    });
  }
  return samples;
}
