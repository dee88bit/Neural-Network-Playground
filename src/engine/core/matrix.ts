/**
 * Deterministic PRNG (Mulberry32) so simulations, weight initialization,
 * and dataset generation are 100% reproducible across browsers.
 */
export function createRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Standard normal sample via Box-Muller transform. */
export function gaussian(rng: () => number): number {
  let u1 = 0;
  let u2 = 0;
  while (u1 <= 1e-12) u1 = rng();
  u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

/**
 * Tiny Float32Array-backed dense matrix in row-major order.
 * Accumulations during multiplication use JS double precision before writing back to Float32Array.
 */
export class Matrix {
  public readonly rows: number;
  public readonly cols: number;
  public readonly data: Float32Array;

  constructor(rows: number, cols: number, data?: Float32Array) {
    this.rows = rows;
    this.cols = cols;
    this.data = data ? data : new Float32Array(rows * cols);
    if (this.data.length !== rows * cols) {
      throw new Error(`Matrix data length ${this.data.length} !== ${rows}x${cols}`);
    }
  }

  static zeros(rows: number, cols: number): Matrix {
    return new Matrix(rows, cols);
  }

  static from2D(arr: number[][]): Matrix {
    const rows = arr.length;
    const cols = rows > 0 ? arr[0].length : 0;
    const data = new Float32Array(rows * cols);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        data[r * cols + c] = arr[r][c];
      }
    }
    return new Matrix(rows, cols, data);
  }

  static randomXavier(rows: number, cols: number, rng: () => number, scale = 1.0): Matrix {
    const std = Math.sqrt(2.0 / (rows + cols)) * scale;
    const data = new Float32Array(rows * cols);
    for (let i = 0; i < data.length; i++) {
      data[i] = gaussian(rng) * std;
    }
    return new Matrix(rows, cols, data);
  }

  static randomHe(rows: number, cols: number, rng: () => number, scale = 1.0): Matrix {
    const std = Math.sqrt(2.0 / Math.max(1, cols)) * scale;
    const data = new Float32Array(rows * cols);
    for (let i = 0; i < data.length; i++) {
      data[i] = gaussian(rng) * std;
    }
    return new Matrix(rows, cols, data);
  }

  get(r: number, c: number): number {
    return this.data[r * this.cols + c];
  }

  set(r: number, c: number, value: number): void {
    this.data[r * this.cols + c] = value;
  }

  zero(): void {
    this.data.fill(0);
  }

  clone(): Matrix {
    return new Matrix(this.rows, this.cols, new Float32Array(this.data));
  }

  to2D(): number[][] {
    const out: number[][] = new Array(this.rows);
    for (let r = 0; r < this.rows; r++) {
      const row: number[] = new Array(this.cols);
      const offset = r * this.cols;
      for (let c = 0; c < this.cols; c++) {
        row[c] = this.data[offset + c];
      }
      out[r] = row;
    }
    return out;
  }
}

/** Computes y = W * x + b (if b provided). */
export function matVecMul(W: Matrix, x: Float32Array, b?: Float32Array, out?: Float32Array): Float32Array {
  const rows = W.rows;
  const cols = W.cols;
  const res = out ?? new Float32Array(rows);
  const wData = W.data;
  for (let r = 0; r < rows; r++) {
    let sum = b ? b[r] : 0;
    const offset = r * cols;
    for (let c = 0; c < cols; c++) {
      sum += wData[offset + c] * x[c];
    }
    res[r] = sum;
  }
  return res;
}

/** Computes x = W^T * y. */
export function matTVecMul(W: Matrix, y: Float32Array, out?: Float32Array): Float32Array {
  const rows = W.rows;
  const cols = W.cols;
  const res = out ?? new Float32Array(cols);
  if (out) res.fill(0);
  const wData = W.data;
  for (let r = 0; r < rows; r++) {
    const yr = y[r];
    if (yr === 0) continue;
    const offset = r * cols;
    for (let c = 0; c < cols; c++) {
      res[c] += wData[offset + c] * yr;
    }
  }
  return res;
}

/** Accumulates target += a * b^T (outer product). */
export function outerAddInPlace(target: Matrix, a: Float32Array, b: Float32Array): void {
  const rows = target.rows;
  const cols = target.cols;
  const tData = target.data;
  for (let r = 0; r < rows; r++) {
    const ar = a[r];
    if (ar === 0) continue;
    const offset = r * cols;
    for (let c = 0; c < cols; c++) {
      tData[offset + c] += ar * b[c];
    }
  }
}

export function outerProduct2D(a: Float32Array, b: Float32Array): number[][] {
  const out: number[][] = new Array(a.length);
  for (let r = 0; r < a.length; r++) {
    const row: number[] = new Array(b.length);
    const ar = a[r];
    for (let c = 0; c < b.length; c++) {
      row[c] = ar * b[c];
    }
    out[r] = row;
  }
  return out;
}

export function vecAddInPlace(target: Float32Array, add: Float32Array): void {
  for (let i = 0; i < target.length; i++) {
    target[i] += add[i];
  }
}

export function vecSubScaledInPlace(target: Float32Array, grad: Float32Array, scale: number): void {
  for (let i = 0; i < target.length; i++) {
    target[i] -= scale * grad[i];
  }
}

export function matSubScaledInPlace(target: Matrix, grad: Matrix, scale: number): void {
  const t = target.data;
  const g = grad.data;
  for (let i = 0; i < t.length; i++) {
    t[i] -= scale * g[i];
  }
}

export function l2Norm(v: Float32Array | number[]): number {
  let sum = 0;
  for (let i = 0; i < v.length; i++) {
    sum += v[i] * v[i];
  }
  return Math.sqrt(sum);
}

export function matrixFrobeniusNorm(m: Matrix): number {
  let sum = 0;
  const d = m.data;
  for (let i = 0; i < d.length; i++) {
    sum += d[i] * d[i];
  }
  return Math.sqrt(sum);
}

export function clipVectorInPlace(v: Float32Array, maxNorm: number): void {
  const norm = l2Norm(v);
  if (norm > maxNorm && norm > 0) {
    const scale = maxNorm / norm;
    for (let i = 0; i < v.length; i++) {
      v[i] *= scale;
    }
  }
}

export function clipMatrixInPlace(m: Matrix, maxNorm: number): void {
  const norm = matrixFrobeniusNorm(m);
  if (norm > maxNorm && norm > 0) {
    const scale = maxNorm / norm;
    const d = m.data;
    for (let i = 0; i < d.length; i++) {
      d[i] *= scale;
    }
  }
}

export function concatVec(a: Float32Array, b: Float32Array, out?: Float32Array): Float32Array {
  const res = out ?? new Float32Array(a.length + b.length);
  res.set(a, 0);
  res.set(b, a.length);
  return res;
}

export function shuffleIndices(n: number, rng: () => number): number[] {
  const idx = new Array<number>(n);
  for (let i = 0; i < n; i++) idx[i] = i;
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = idx[i];
    idx[i] = idx[j];
    idx[j] = tmp;
  }
  return idx;
}

export function argmax(v: Float32Array | number[]): number {
  let best = 0;
  let bestVal = v[0];
  for (let i = 1; i < v.length; i++) {
    if (v[i] > bestVal) {
      bestVal = v[i];
      best = i;
    }
  }
  return best;
}

export function toNumberArray(v: Float32Array): number[] {
  return Array.from(v);
}

/** Downsamples large 2D matrices only when strictly needed for UI preview; preserves small ones verbatim. */
export function matrixToPreview2D(m: Matrix, maxRows = 16, maxCols = 16): number[][] {
  if (m.rows <= maxRows && m.cols <= maxCols) return m.to2D();
  const rows = Math.min(m.rows, maxRows);
  const cols = Math.min(m.cols, maxCols);
  const out: number[][] = new Array(rows);
  for (let r = 0; r < rows; r++) {
    const sr = Math.min(m.rows - 1, Math.floor((r / rows) * m.rows));
    const row: number[] = new Array(cols);
    for (let c = 0; c < cols; c++) {
      const sc = Math.min(m.cols - 1, Math.floor((c / cols) * m.cols));
      row[c] = m.get(sr, sc);
    }
    out[r] = row;
  }
  return out;
}
