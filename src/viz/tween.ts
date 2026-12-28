// Utility functions for smooth 60fps Canvas tweening and high-contrast theming

export function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

export function easeOutCubic(t: number): number {
  const u = 1 - clamp(t, 0, 1);
  return 1 - u * u * u;
}

export function easeInOutCubic(t: number): number {
  const x = clamp(t, 0, 1);
  return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
}

export interface Palette {
  bg: string;
  surface: string;
  border: string;
  text: string;
  muted: string;
  posWeight: string;
  negWeight: string;
  fwdPulse: string;
  bwdPulse: string;
  updateFlash: string;
  cellBelt: string;
  gateOpen: string;
  gateClosed: string;
  gridLine: string;
}

export function getPalette(theme: 'dark' | 'light'): Palette {
  if (theme === 'dark') {
    return {
      bg: '#0b1120',
      surface: '#111827',
      border: '#334155',
      text: '#f1f5f9',
      muted: '#94a3b8',
      posWeight: '#3b82f6',
      negWeight: '#f97316',
      fwdPulse: '#38bdf8',
      bwdPulse: '#f43f5e',
      updateFlash: '#10b981',
      cellBelt: '#14b8a6',
      gateOpen: '#22d3ee',
      gateClosed: '#334155',
      gridLine: 'rgba(148, 163, 184, 0.14)',
    };
  }
  return {
    bg: '#f8fafc',
    surface: '#ffffff',
    border: '#cbd5e1',
    text: '#0f172a',
    muted: '#475569',
    posWeight: '#2563eb',
    negWeight: '#ea580c',
    fwdPulse: '#0284c7',
    bwdPulse: '#e11d48',
    updateFlash: '#059669',
    cellBelt: '#0d9488',
    gateOpen: '#0891b2',
    gateClosed: '#cbd5e1',
    gridLine: 'rgba(15, 23, 42, 0.1)',
  };
}

/** Diverging blue (+) / slate (0) / orange (-) color for weights or activations. */
export function weightColor(val: number, alpha = 1): string {
  const t = clamp(val, -1, 1);
  if (t >= 0) {
    // interpolate neutral -> blue-500 (#3b82f6)
    const r = Math.round(lerp(148, 59, t));
    const g = Math.round(lerp(163, 130, t));
    const b = Math.round(lerp(184, 246, t));
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
  }
  const s = -t;
  // interpolate neutral -> orange-500 (#f97316)
  const r = Math.round(lerp(148, 249, s));
  const g = Math.round(lerp(163, 115, s));
  const b = Math.round(lerp(184, 22, s));
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

export function fmtNum(v: number | undefined, digits = 2): string {
  if (v === undefined || Number.isNaN(v)) return '—';
  return v.toFixed(digits);
}
