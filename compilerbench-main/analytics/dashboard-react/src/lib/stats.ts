// Pure helpers used by the charts. Unit-tested in stats.test.ts.

export function fmt(v: number | null | undefined, digits = 3): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  return Math.abs(v) >= 1000 ? Math.round(v).toLocaleString("en-US") : v.toFixed(digits);
}

export function pct(v: number | null | undefined, digits = 1): string {
  return v === null || v === undefined ? "–" : `${(v * 100).toFixed(digits)}%`;
}

/** Shared-range histogram so two distributions can be overlaid. Returns densities (sum to 1 per series). */
export function histograms(series: (number[] | null)[], bins = 40): { lo: number; hi: number; counts: (number[] | null)[] } {
  const all = series.flatMap((s) => s ?? []);
  if (all.length === 0) return { lo: 0, hi: 0, counts: series.map(() => null) };
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of all) {
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  const width = (hi - lo) / bins || 1;
  const counts = series.map((s) => {
    if (!s || s.length === 0) return null;
    const h = new Array<number>(bins).fill(0);
    for (const v of s) h[Math.min(bins - 1, Math.floor((v - lo) / width))] += 1;
    return h.map((c) => c / s.length);
  });
  return { lo, hi, counts };
}

export function median(xs: number[]): number | null {
  if (xs.length === 0) return null;
  const s = [...xs].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/** Linear map from a domain to a pixel range. */
export function scale(d0: number, d1: number, r0: number, r1: number): (v: number) => number {
  const span = d1 - d0 || 1;
  return (v) => r0 + ((v - d0) / span) * (r1 - r0);
}

export function configLabel(c: Record<string, unknown>): string {
  return Object.values(c)
    .filter((v) => v !== null && v !== undefined)
    .join(" · ");
}
