import { useEffect, useState } from "react";
import { api, CompareResult, Health, Metric, Run } from "./api";
import {
  EnergyPanel, HistoryPanel, InvestigationPanel, Kpis, LatencyPanel, LlmPanel, OperatorPanel, RegressionPanel,
  TradeoffExplorer,
} from "./components/Panels";

function Card({ title, span, children }: { title: string; span: 4 | 6 | 8 | 12; children: React.ReactNode }) {
  return <section className={`card s${span}`}><h2>{title}</h2>{children}</section>;
}

export default function App() {
  const [mode, setMode] = useState("");
  const [runs, setRuns] = useState<Run[]>([]);
  const [base, setBase] = useState("");
  const [cand, setCand] = useState("");
  const [health, setHealth] = useState<Health | null>(null);
  const [metrics, setMetrics] = useState<Metric[]>([]);
  const [cmp, setCmp] = useState<CompareResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.runs(mode).then((rs) => {
      setRuns(rs);
      setBase(rs.length > 1 ? rs[rs.length - 2].run_id : rs[0]?.run_id ?? "");
      setCand(rs[rs.length - 1]?.run_id ?? "");
    }).catch((e) => setError(String(e)));
    api.health().then(setHealth).catch(() => setHealth(null));
  }, [mode]);

  useEffect(() => {
    if (!cand) return;
    api.metrics(cand).then(setMetrics).catch((e) => setError(String(e)));
  }, [cand]);

  useEffect(() => {
    if (base && cand) api.compare(base, cand).then(setCmp).catch(() => setCmp(null));
  }, [base, cand]);

  const runOf = (id: string) => runs.find((r) => r.run_id === id);
  const label = (r: Run) => `${r.label ?? r.run_id} · ${r.mode} · ${String(r.hardware.chip ?? r.hardware.processor ?? "").slice(0, 18)}`;
  const missing = Object.entries(health?.missing_metrics ?? {});

  return (
    <>
      <header>
        <h1>CompilerBench analytics</h1>
        <label>Mode <select value={mode} onChange={(e) => setMode(e.target.value)}>
          <option value="">all</option><option>production</option><option>smoke</option><option>llm</option>
        </select></label>
        <label>Baseline <select value={base} onChange={(e) => setBase(e.target.value)}>{runs.map((r) => <option key={r.run_id} value={r.run_id}>{label(r)}</option>)}</select></label>
        <label>Candidate <select value={cand} onChange={(e) => setCand(e.target.value)}>{runs.map((r) => <option key={r.run_id} value={r.run_id}>{label(r)}</option>)}</select></label>
        <span className="muted">{health?.latest_ingest_age_h == null ? "no data ingested" : `latest ingest ${health.latest_ingest_age_h.toFixed(1)} h ago · ${health.runs} runs`}</span>
        {cand && <a className="muted" href={api.csvUrl(cand)}>export CSV</a>}
      </header>
      {error && <div className="banner">{error}</div>}
      {runs.length === 0 && !error && <div className="banner">The store is empty. Run <code>python -m analytics.ingest</code> after a benchmark run.</div>}
      {missing.length > 0 && <div className="banner">Missing metrics: {missing.map(([r, m]) => `${r}: ${m.join(", ")}`).join(" · ")}</div>}
      <main>
        <Card title="Candidate run" span={12}><Kpis metrics={metrics} /></Card>
        <Card title="Accuracy / latency constraint explorer" span={12}><TradeoffExplorer runId={cand} /></Card>
        <Card title="Latency distribution" span={6}><LatencyPanel base={base} cand={cand} metrics={metrics} /></Card>
        <Card title="Operator drill-down (kernel time per op type)" span={6}><OperatorPanel metrics={metrics} /></Card>
        <Card title="History (same hardware as candidate)" span={6}><HistoryPanel run={runOf(cand)} metrics={metrics} /></Card>
        <Card title="Power and energy" span={6}><EnergyPanel metrics={metrics} /></Card>
        <Card title="On-device LLM" span={12}><LlmPanel metrics={metrics} /></Card>
        <Card title="Regression check" span={12}><RegressionPanel result={cmp} /></Card>
        <Card title="Investigation" span={12}><InvestigationPanel base={base} cand={cand} /></Card>
      </main>
    </>
  );
}
