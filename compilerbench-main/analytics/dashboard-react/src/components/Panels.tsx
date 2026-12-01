import { useEffect, useMemo, useState } from "react";
import { api, CompareResult, Investigation, Metric, Run, TradeoffRow } from "../api";
import { configLabel, fmt } from "../lib/stats";
import { Bars, Empty, Histogram, Line, Scatter } from "./Charts";

const pairKey = (m: Metric) => `${m.stage}|${m.variant}`;

export function Kpis({ metrics }: { metrics: Metric[] }) {
  const by = (name: string) => metrics.filter((m) => m.metric === name);
  const fastest = [...by("latency_p50_ms")].sort((a, b) => a.value - b.value)[0];
  const best = [...by("top1_pct")].sort((a, b) => b.value - a.value)[0];
  const val = by("correctness_passed");
  const energy = by("energy_mj_per_inference")[0] ?? by("energy_mj_per_token")[0];
  const decode = [...by("decode_tokens_per_s")].sort((a, b) => b.value - a.value)[0];
  const tiles: [string, string, string][] = [
    ["Fastest p50", fastest ? `${fmt(fastest.value)} ms` : "–", fastest ? `${fastest.stage}/${fastest.variant}` : ""],
    ["Best top-1", best ? `${fmt(best.value, 2)}%` : "–", best ? `${best.stage}/${best.variant}` : ""],
    ["Validated variants", val.length ? `${val.filter((v) => v.value).length} / ${val.length}` : "–", "passed every correctness contract"],
    decode
      ? ["LLM decode", `${fmt(decode.value, 1)} tok/s`, `${decode.variant}, ${configLabel(decode.config)}`]
      : ["Energy", energy ? `${fmt(energy.value, 2)} ${energy.unit}` : "not measured", energy ? energy.variant : "needs powermetrics (root) on the Mac"],
  ];
  return (
    <div className="kpis">
      {tiles.map(([k, v, s]) => (
        <div className="kpi" key={k}><span className="muted">{k}</span><b>{v}</b><span className="muted">{s}</span></div>
      ))}
    </div>
  );
}

export function TradeoffExplorer({ runId }: { runId: string }) {
  const [drop, setDrop] = useState(1);
  const [lat, setLat] = useState(5);
  const [rows, setRows] = useState<TradeoffRow[]>([]);
  useEffect(() => {
    if (runId) api.tradeoff(runId, drop, lat).then(setRows).catch(() => setRows([]));
  }, [runId, drop, lat]);
  return (
    <div className="grid2">
      <div>
        <div className="row">
          <label>Max accuracy drop <input type="range" min={0} max={5} step={0.1} value={drop} onChange={(e) => setDrop(+e.target.value)} /> {drop.toFixed(1)} pp</label>
          <label>Max latency <input type="range" min={0.1} max={20} step={0.1} value={lat} onChange={(e) => setLat(+e.target.value)} /> {lat.toFixed(1)} ms</label>
        </div>
        <div className="scroll">
          <table>
            <thead><tr><th>Stage / variant</th><th>Config</th><th>p50</th><th>Top-1</th><th>Δ pp</th><th>Validated</th><th /></tr></thead>
            <tbody>
              {rows.map((r, i) => (
                <tr key={i} className={r.meets_constraints ? "" : "muted"}>
                  <td>{r.stage.replace(/^stage/, "")} / {r.variant}</td>
                  <td>{configLabel(r.config)}</td>
                  <td>{fmt(r.latency_ms)} ms</td>
                  <td>{fmt(r.top1, 2)}%</td>
                  <td>{r.drop_pp === null ? "–" : (-r.drop_pp).toFixed(2)}</td>
                  <td>{r.validated ? "yes" : <span className="pill regression">no</span>}</td>
                  <td>{r.meets_constraints && <span className="pill improvement">meets</span>}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {rows.length === 0 && <Empty text="No variants with both accuracy and latency in this run." />}
        </div>
      </div>
      <Scatter points={rows.map((r) => ({ x: r.latency_ms, y: r.top1, on: r.meets_constraints, title: `${r.variant}: ${fmt(r.latency_ms)} ms, ${fmt(r.top1, 2)}%` }))} />
    </div>
  );
}

export function LatencyPanel({ base, cand, metrics }: { base: string; cand: string; metrics: Metric[] }) {
  const pairs = useMemo(() => [...new Set(metrics.filter((m) => m.metric === "latency_p50_ms").map(pairKey))], [metrics]);
  const [sel, setSel] = useState("");
  const [data, setData] = useState<[number[] | null, number[] | null]>([null, null]);
  const choice = pairs.includes(sel) ? sel : pairs[0] ?? "";
  useEffect(() => {
    if (!choice) return;
    const [stage, variant] = choice.split("|");
    Promise.all([api.samples(base, stage, variant), api.samples(cand, stage, variant)]).then(([b, c]) => setData([b, c]));
  }, [choice, base, cand]);
  if (!choice) return <Empty text="No latency samples in this run." />;
  return (
    <>
      <div className="row"><select value={choice} onChange={(e) => setSel(e.target.value)}>{pairs.map((p) => <option key={p}>{p}</option>)}</select></div>
      <Histogram base={data[0]} cand={data[1]} />
    </>
  );
}

export function OperatorPanel({ metrics }: { metrics: Metric[] }) {
  const ops = metrics.filter((m) => m.metric.startsWith("op_time_us:"));
  const pairs = [...new Set(ops.map(pairKey))];
  const [sel, setSel] = useState("");
  const choice = pairs.includes(sel) ? sel : pairs[0] ?? "";
  if (!choice) return <Empty text="No operator profile in this run." />;
  const rows = ops.filter((m) => pairKey(m) === choice).sort((a, b) => b.value - a.value).slice(0, 10)
    .map((m) => ({ label: m.metric.split(":")[1], value: m.value }));
  return (
    <>
      <div className="row"><select value={choice} onChange={(e) => setSel(e.target.value)}>{pairs.map((p) => <option key={p}>{p}</option>)}</select></div>
      <Bars rows={rows} unit="µs" />
    </>
  );
}

export function HistoryPanel({ run, metrics }: { run: Run | undefined; metrics: Metric[] }) {
  const pairs = useMemo(() => [...new Set(metrics.filter((m) => ["latency_p50_ms", "decode_tokens_per_s"].includes(m.metric)).map((m) => `${pairKey(m)}|${m.metric}`))], [metrics]);
  const [sel, setSel] = useState("");
  const choice = pairs.includes(sel) ? sel : pairs[0] ?? "";
  const [pts, setPts] = useState<{ label: string; value: number; title: string }[]>([]);
  useEffect(() => {
    if (!choice || !run) return;
    const [stage, variant, metric] = choice.split("|");
    api.series(stage, variant, metric, run.hardware_id).then((s) =>
      setPts(s.map((p) => ({ label: p.label ?? p.run_id, value: p.value, title: `${p.label ?? p.run_id}: ${fmt(p.value)} (${configLabel(p.config)})` }))));
  }, [choice, run]);
  if (!choice) return <Empty text="No history yet." />;
  return (
    <>
      <div className="row"><select value={choice} onChange={(e) => setSel(e.target.value)}>{pairs.map((p) => <option key={p}>{p}</option>)}</select></div>
      <Line points={pts} />
    </>
  );
}

export function LlmPanel({ metrics }: { metrics: Metric[] }) {
  const dec = metrics.filter((m) => m.metric === "decode_tokens_per_s");
  if (dec.length === 0) return <Empty text="No LLM run selected. Ingest one with `python -m analytics.ingest --llm-run runs/llm/<id>`." />;
  const get = (variant: string, metric: string, prompt?: number) =>
    metrics.find((m) => m.variant === variant && m.metric === metric && (prompt === undefined || m.config.prompt_tokens === prompt))?.value;
  return (
    <table>
      <thead><tr><th>Model</th><th>Precision</th><th>Prompt</th><th>Decode</th><th>TTFT</th><th>Bandwidth</th><th>% of measured peak</th><th>Perplexity</th><th>Agrees w/ bf16</th><th>Energy</th></tr></thead>
      <tbody>
        {dec.map((m, i) => {
          const p = m.config.prompt_tokens as number;
          return (
            <tr key={i}>
              <td>{m.variant}</td><td>{String(m.config.precision)}</td><td>{p}</td>
              <td>{fmt(m.value, 1)} tok/s</td>
              <td>{fmt(get(m.variant, "ttft_ms", p), 1)} ms</td>
              <td>{fmt(get(m.variant, "decode_bandwidth_gbs", p), 1)} GB/s</td>
              <td>{fmt(get(m.variant, "decode_bandwidth_pct_of_peak", p), 0)}%</td>
              <td>{fmt(get(m.variant, "perplexity"), 2)}</td>
              <td>{fmt(get(m.variant, "token_agreement_vs_reference"), 2)}</td>
              <td>{fmt(get(m.variant, "energy_mj_per_token"), 1)} mJ/tok</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

export function EnergyPanel({ metrics }: { metrics: Metric[] }) {
  const e = metrics.filter((m) => m.metric.startsWith("energy"));
  if (e.length === 0) return <Empty text="No power telemetry in this run. Energy needs powermetrics (root) on the Mac: stage 6, the sustained experiment, or the LLM benchmark with --energy." />;
  return (
    <table><tbody>
      {e.map((m, i) => <tr key={i}><td>{m.variant}</td><td>{m.metric}</td><td>{fmt(m.value, 2)} {m.unit}</td></tr>)}
    </tbody></table>
  );
}

export function RegressionPanel({ result }: { result: CompareResult | null }) {
  if (!result) return <Empty text="Pick a baseline and a candidate." />;
  const rows = result.rows.filter((r) => r.verdict !== "no_change" && r.verdict !== "untracked");
  const diffs = Object.keys(result.compatibility.differences ?? {});
  return (
    <>
      <div className="row">
        <span className={`pill ${result.verdict}`}>{result.verdict}</span>
        {diffs.length > 0 && <span className="muted">not comparable: {JSON.stringify(result.compatibility.differences)}</span>}
        {Object.keys(result.compatibility.runtime_version_changes ?? {}).length > 0 &&
          <span className="muted">runtime changes: {JSON.stringify(result.compatibility.runtime_version_changes)}</span>}
      </div>
      <div className="scroll">
        <table>
          <thead><tr><th>Verdict</th><th>Stage / variant</th><th>Metric</th><th>Base</th><th>Candidate</th><th>Change</th><th>95% CI</th><th>Threshold</th></tr></thead>
          <tbody>
            {rows.length === 0 && <tr><td colSpan={8} className="muted">No metric outside its threshold.</td></tr>}
            {rows.map((r, i) => (
              <tr key={i}>
                <td><span className={`pill ${r.verdict}`}>{r.verdict}</span></td>
                <td>{r.stage} / {r.variant}</td><td>{r.metric}</td><td>{fmt(r.base)}</td><td>{fmt(r.cand)}</td>
                <td>{r.change_rel !== undefined ? `${(r.change_rel * 100).toFixed(1)}%` : fmt(r.change_abs ?? null, 2)}</td>
                <td>{r.ci ? r.ci.map((v) => `${(v * 100).toFixed(1)}%`).join(" … ") : "–"}</td>
                <td>{r.threshold == null ? "any" : r.threshold < 1 ? `${(r.threshold * 100).toFixed(1)}%` : r.threshold}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

export function InvestigationPanel({ base, cand }: { base: string; cand: string }) {
  const [question, setQuestion] = useState("");
  const [res, setRes] = useState<Investigation | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const go = () => {
    setBusy(true);
    setErr(null);
    api.investigate(base, cand, question).then(setRes).catch((e) => setErr(String(e))).finally(() => setBusy(false));
  };
  const groups = (["confirmed", "observed", "hypothesis", "missing"] as const)
    .map((c) => [c, res?.findings.filter((f) => f.category === c) ?? []] as const)
    .filter(([, fs]) => fs.length > 0);
  return (
    <>
      <div className="row">
        <input style={{ flex: 1 }} value={question} onChange={(e) => setQuestion(e.target.value)}
          placeholder="e.g. Why did INT8 inference become slower after the runtime upgrade?" />
        <button onClick={go} disabled={busy || !base || !cand}>{busy ? "Investigating…" : "Investigate"}</button>
      </div>
      {err && <p className="pill regression">{err}</p>}
      {!res && !err && <Empty text="Findings are labelled observed / hypothesis / confirmed / missing. Confirmed requires an ablation run." />}
      {res && (
        <div>
          <p>Verdict: <span className={`pill ${res.verdict}`}>{res.verdict}</span>
            {!res.narrative_check.ok && <span className="pill regression">unsupported numbers: {res.narrative_check.unsupported_numbers.join(", ")}</span>}
          </p>
          {groups.map(([cat, fs]) => (
            <div key={cat}>
              <h3 className={`cat ${cat}`}>{cat}</h3>
              <ul>{fs.map((f, i) => <li key={i}><code>{f.kind}</code> {f.statement}</li>)}</ul>
            </div>
          ))}
        </div>
      )}
    </>
  );
}
