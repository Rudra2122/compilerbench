// Typed client for the read-only analytics API (analytics/api/app.py).

export interface Run {
  run_id: string;
  mode: string;
  label: string | null;
  created_unix: number | null;
  ingested_unix: number | null;
  git_commit: string | null;
  hardware_id: string;
  hardware: Record<string, unknown>;
  versions: Record<string, string>;
}

export type Config = Record<string, string | number | null>;

export interface Metric {
  run_id: string;
  stage: string;
  variant: string;
  config_key: string;
  config: Config;
  metric: string;
  value: number;
  unit: string;
  n: number | null;
}

export interface TradeoffRow {
  stage: string;
  variant: string;
  config: Config;
  latency_ms: number;
  top1: number;
  drop_pp: number | null;
  validated: boolean;
  meets_constraints: boolean;
}

export interface CompareRow {
  stage: string;
  variant: string;
  metric: string;
  base: number;
  cand: number;
  verdict: string;
  change_rel?: number;
  change_abs?: number;
  ci?: [number, number] | null;
  threshold?: number | null;
}

export interface CompareResult {
  verdict: string;
  compatibility: { compatible: boolean; differences: Record<string, unknown>; runtime_version_changes?: Record<string, unknown> };
  rows: CompareRow[];
}

export interface Finding {
  category: "observed" | "hypothesis" | "confirmed" | "missing";
  kind: string;
  statement: string;
  evidence: string[];
}

export interface Investigation {
  verdict: string;
  findings: Finding[];
  narrative: string;
  narrative_check: { ok: boolean; unsupported_numbers: string[] };
}

export interface Health {
  runs: number;
  latest_ingest_age_h: number | null;
  missing_metrics: Record<string, string[]>;
}

export interface SeriesPoint {
  run_id: string;
  label: string | null;
  created_unix: number | null;
  config: Config;
  value: number;
}

async function get<T>(path: string): Promise<T> {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
  return (await r.json()) as T;
}

const q = (o: Record<string, string | number | undefined>) =>
  Object.entries(o)
    .filter(([, v]) => v !== undefined && v !== "")
    .map(([k, v]) => `${k}=${encodeURIComponent(String(v))}`)
    .join("&");

export const api = {
  runs: (mode?: string) => get<Run[]>(`/api/runs?${q({ mode })}`),
  health: () => get<Health>("/api/health"),
  metrics: (run_id: string) => get<Metric[]>(`/api/metrics?${q({ run_id })}`),
  samples: (run_id: string, stage: string, variant: string) =>
    get<{ samples: number[] }>(`/api/samples?${q({ run_id, stage, variant })}`).then((r) => r.samples).catch(() => null),
  series: (stage: string, variant: string, metric: string, hardware?: string) =>
    get<SeriesPoint[]>(`/api/series?${q({ stage, variant, metric, hardware })}`),
  tradeoff: (run_id: string, max_drop_pp: number, max_latency_ms: number) =>
    get<TradeoffRow[]>(`/api/tradeoff?${q({ run_id, max_drop_pp, max_latency_ms })}`),
  compare: (base: string, cand: string) => get<CompareResult>(`/api/compare?${q({ base, cand })}`),
  investigate: (base: string, cand: string, question: string) =>
    get<Investigation>(`/api/investigate?${q({ base, cand, q: question })}`),
  csvUrl: (run_id: string) => `/api/export.csv?${q({ run_id })}`,
};
