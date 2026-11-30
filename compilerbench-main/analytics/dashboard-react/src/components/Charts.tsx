import { useEffect, useRef, useState } from "react";
import { fmt, histograms, scale } from "../lib/stats";

/** Width of a container, so SVG charts can be sized in pixels. */
export function useWidth<T extends HTMLElement>(fallback = 480): [React.RefObject<T>, number] {
  const ref = useRef<T>(null);
  const [w, setW] = useState(fallback);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setW(Math.max(200, Math.floor(e.contentRect.width))));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, w];
}

export function Empty({ text }: { text: string }) {
  return <p className="muted">{text}</p>;
}

export function Histogram({ base, cand }: { base: number[] | null; cand: number[] | null }) {
  const [ref, W] = useWidth<HTMLDivElement>();
  const H = 220;
  const P = 30;
  const { lo, hi, counts } = histograms([base, cand]);
  if (!counts[0] && !counts[1]) return <div ref={ref}><Empty text="No raw latency samples stored for this variant." /></div>;
  const nb = (counts[0] ?? counts[1])!.length;
  const max = Math.max(...counts.flatMap((c) => c ?? [0]));
  const bw = (W - P - 10) / nb;
  const y = scale(0, max, H - P, 20);
  return (
    <div ref={ref}>
      <svg width={W} height={H} role="img" aria-label="latency histogram, baseline vs candidate">
        {counts.map((c, s) =>
          c?.map((v, i) => (
            <rect key={`${s}-${i}`} x={P + i * bw + (s ? bw / 2 : 0)} y={y(v)} width={bw / 2} height={H - P - y(v)}
              fill={s ? "var(--cand)" : "var(--base)"} />
          )),
        )}
        <text x={P} y={H - 8}>{fmt(lo)} ms</text>
        <text x={W - 10} y={H - 8} textAnchor="end">{fmt(hi)} ms</text>
        <text x={P} y={12}>■ baseline ({base?.length ?? 0})</text>
        <text x={P + 150} y={12} style={{ fill: "var(--cand)" }}>■ candidate ({cand?.length ?? 0})</text>
      </svg>
    </div>
  );
}

export function Bars({ rows, unit }: { rows: { label: string; value: number }[]; unit: string }) {
  const [ref, W] = useWidth<HTMLDivElement>();
  if (rows.length === 0) return <div ref={ref}><Empty text="No data." /></div>;
  const max = Math.max(...rows.map((r) => r.value));
  const x = scale(0, max, 0, W - 260);
  return (
    <div ref={ref}>
      <svg width={W} height={rows.length * 22 + 6}>
        {rows.map((r, i) => (
          <g key={r.label}>
            <text x={0} y={i * 22 + 15}>{r.label}</text>
            <rect x={170} y={i * 22 + 4} width={Math.max(1, x(r.value))} height={14} fill="var(--accent)" />
            <text x={176 + x(r.value)} y={i * 22 + 15}>{fmt(r.value, 1)} {unit}</text>
          </g>
        ))}
      </svg>
    </div>
  );
}

export function Line({ points }: { points: { label: string; value: number; title: string }[] }) {
  const [ref, W] = useWidth<HTMLDivElement>();
  const H = 200;
  const P = 34;
  if (points.length === 0) return <div ref={ref}><Empty text="No history for this variant on this hardware." /></div>;
  const vs = points.map((p) => p.value);
  const lo = Math.min(...vs) * 0.95;
  const hi = Math.max(...vs) * 1.05;
  const x = scale(0, Math.max(1, points.length - 1), P, W - 10);
  const y = scale(lo, hi, H - P, 10);
  return (
    <div ref={ref}>
      <svg width={W} height={H}>
        <polyline fill="none" stroke="var(--accent)" strokeWidth={2} points={points.map((p, i) => `${x(i)},${y(p.value)}`).join(" ")} />
        {points.map((p, i) => (
          <circle key={i} cx={x(i)} cy={y(p.value)} r={3.5} fill="var(--accent)"><title>{p.title}</title></circle>
        ))}
        <text x={4} y={14}>{fmt(hi)}</text>
        <text x={P} y={H - 8}>{points[0].label.slice(0, 22)}</text>
        <text x={W - 10} y={H - 8} textAnchor="end">{points[points.length - 1].label.slice(0, 22)}</text>
      </svg>
    </div>
  );
}

export function Scatter({ points }: { points: { x: number; y: number; on: boolean; title: string }[] }) {
  const [ref, W] = useWidth<HTMLDivElement>(320);
  const H = 280;
  const P = 36;
  if (points.length === 0) return <div ref={ref}><Empty text="No variants with both accuracy and latency." /></div>;
  const lx = points.map((p) => Math.log10(p.x));
  const ys = points.map((p) => p.y);
  const x = scale(Math.min(...lx) - 0.05, Math.max(...lx) + 0.05, P, W - 10);
  const y = scale(Math.min(...ys) - 0.5, Math.max(...ys) + 0.5, H - P, 10);
  return (
    <div ref={ref}>
      <svg width={W} height={H}>
        <line x1={P} y1={H - P} x2={W - 10} y2={H - P} stroke="var(--line)" />
        <line x1={P} y1={10} x2={P} y2={H - P} stroke="var(--line)" />
        <text x={W / 2} y={H - 8} textAnchor="middle">p50 latency (ms, log)</text>
        <text x={12} y={H / 2} transform={`rotate(-90 12 ${H / 2})`} textAnchor="middle">top-1 %</text>
        {points.map((p, i) => (
          <circle key={i} cx={x(Math.log10(p.x))} cy={y(p.y)} r={5} opacity={0.85}
            fill={p.on ? "var(--accent)" : "var(--base)"}><title>{p.title}</title></circle>
        ))}
      </svg>
    </div>
  );
}
