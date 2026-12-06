import { useEffect, useMemo, useState } from "react";
import { api, fmt, pct, cls } from "../api.js";
import DataTable from "../components/DataTable.jsx";
import { MultiLine, PnlBars } from "../components/viz.jsx";

const sign = (v, d = 0) => (v == null ? "-" : `${v > 0 ? "+" : ""}${fmt(v, d)}`);
const pctv = (v, d = 1) => (v == null ? "-" : `${v.toFixed(d)}%`);
const when = (ts) => (ts ? ts.slice(0, 16).replace("T", " ") : "-");
const money = (v) => <span className={cls(v)}>{sign(v)}</span>;

const short = (k) => (k === "macd_baseline" ? "Baseline" : k.slice(0, 4).toUpperCase());

function Kpi({ label, value, sub, tone }) {
  return (
    <div className="kpi">
      <div className="k-label">{label}</div>
      <div className={`k-value ${tone || ""}`}>{value}</div>
      {sub && <div className="k-sub">{sub}</div>}
    </div>
  );
}

// a cell tinted green/red by how big the result is compared with the largest one on the page
function Heat({ v, max, trades }) {
  if (!trades) return <span className="hint">-</span>;
  const t = Math.min(1, Math.abs(v) / (max || 1));
  const bg = v >= 0 ? `rgba(46,204,113,${0.12 + 0.5 * t})` : `rgba(255,92,92,${0.12 + 0.5 * t})`;
  return <span className="heat" style={{ background: bg, padding: "2px 6px", borderRadius: 3, display: "inline-block", minWidth: 56 }} title={`${trades} trades`}>{sign(v)}</span>;
}

function StockDetail({ symbol, mode, onOpenChart }) {
  const [d, setD] = useState(null);
  useEffect(() => {
    let alive = true;
    setD(null);
    const load = () => api(`/api/stocks/detail?symbol=${encodeURIComponent(symbol)}&mode=${mode}`).then((r) => alive && setD(r)).catch(() => {});
    load();
    const id = setInterval(load, 15000);
    return () => { alive = false; clearInterval(id); };
  }, [symbol, mode]);

  const curve = useMemo(() => {
    if (!d) return { rows: [], lines: [] };
    const used = d.per_system.filter((s) => s.equity.length);
    const events = used.flatMap((s) => s.equity.map((e) => ({ ts: e.ts, key: s.key, net: e.net }))).sort((a, b) => (a.ts < b.ts ? -1 : 1));
    const last = {};
    const rows = events.map((e, i) => { last[e.key] = e.net; return { n: i + 1, ts: e.ts, ...last }; });
    return { rows, lines: used.map((s) => ({ key: s.key, name: s.system })) };
  }, [d]);

  if (!d) return <p className="hint">loading {symbol}...</p>;
  const t = d.totals;
  return (
    <div className="inspector">
      <div className="inspector-head">
        <h2>{d.symbol}</h2><span className="hint">{d.company} {d.industry ? `- ${d.industry}` : ""}</span>
        <button className="ghost" onClick={() => onOpenChart(d.symbol)}>open price chart</button>
      </div>
      <div className="kpi-grid">
        <Kpi label="Net P&L" value={sign(t.net)} tone={cls(t.net)} sub={`gross ${sign(t.gross)} - costs ${fmt(t.costs)}`} />
        <Kpi label="Trades" value={t.trades} sub={`${t.wins} won`} />
        <Kpi label="Win rate" value={pct(t.win_rate)} />
        <Kpi label="Avg return / trade" value={pctv(t.avg_return_pct, 2)} />
        <Kpi label="Best / worst trade" value={`${fmt(t.best)} / ${fmt(t.worst)}`} />
      </div>
      <div className="chart-grid">
        <PnlBars title={`${d.symbol}: net P&L by system`} hint="which strategy made or lost money in this stock" data={d.per_system.filter((s) => s.trades)}
                 xKey="system" yKey="net" height={240} />
        <MultiLine title="Cumulative net P&L per system" hint="after each closed trade in this stock" rows={curve.rows} lines={curve.lines} />
      </div>
      <p className="section-label">Result of every system in {d.symbol}</p>
      <DataTable rows={d.per_system} rowKey={(r) => r.key} initialSort={{ key: "net", dir: "desc" }} columns={[
        { key: "system", label: "System" }, { key: "strategy_id", label: "Strategy", render: (r) => <span className="mono">{r.strategy_id}</span> },
        { key: "trades", label: "Trades", align: "right" }, { key: "win_rate", label: "Win %", align: "right", render: (r) => pct(r.win_rate) },
        { key: "gross", label: "Gross", align: "right", render: (r) => money(r.gross) }, { key: "costs", label: "Costs", align: "right", render: (r) => fmt(r.costs) },
        { key: "net", label: "Net P&L", align: "right", render: (r) => money(r.net) },
        { key: "open", label: "Open now", align: "right", sort: (r) => r.open_positions.length,
          render: (r) => (r.open_positions.length ? r.open_positions.map((p) => `${p.qty} @ ${fmt(p.entry_price, 2)} (${sign(p.unrealized)})`).join(", ") : "-") },
      ]} />
      {d.trades.length > 0 && (
        <>
          <p className="section-label" style={{ marginTop: 18 }}>Closed trades in {d.symbol} (newest first)</p>
          <DataTable rows={d.trades} rowKey={(r, i) => i} pageSize={20} columns={[
            { key: "system", label: "System" }, { key: "side", label: "Side" }, { key: "qty", label: "Qty", align: "right" },
            { key: "entry_ts", label: "Bought", render: (r) => <>{when(r.entry_ts)} @ {fmt(r.entry_price, 2)}</> },
            { key: "exit_ts", label: "Sold", render: (r) => <>{when(r.exit_ts)} @ {fmt(r.exit_price, 2)}</> },
            { key: "exit_reason", label: "Exit" }, { key: "costs", label: "Costs", align: "right", render: (r) => fmt(r.costs) },
            { key: "net", label: "Net", align: "right", render: (r) => money(r.net) },
            { key: "return_pct", label: "Return", align: "right", render: (r) => <span className={cls(r.return_pct)}>{pctv(r.return_pct, 2)}</span> },
          ]} />
        </>
      )}
    </div>
  );
}

export default function Stocks({ onSelectSymbol }) {
  const [data, setData] = useState(null);
  const [mode, setMode] = useState("paper");
  const [query, setQuery] = useState("");
  const [onlyTraded, setOnlyTraded] = useState(false);
  const [onlyUniverse, setOnlyUniverse] = useState(true);
  const [selected, setSelected] = useState(null);

  useEffect(() => {
    let alive = true;
    const load = () => api(`/api/stocks?mode=${mode}`).then((d) => alive && setData(d)).catch(() => {});
    load();
    const id = setInterval(load, 10000);
    return () => { alive = false; clearInterval(id); };
  }, [mode]);

  const stocks = data?.stocks || [];
  const shown = stocks.filter((s) => (!onlyUniverse || s.in_universe) && (!onlyTraded || s.trades > 0 || s.open_positions.length > 0)
    && (!query || `${s.symbol} ${s.company} ${s.industry}`.toLowerCase().includes(query.toLowerCase())));
  const traded = stocks.filter((s) => s.trades > 0);
  const byNet = [...traded].sort((a, b) => b.net - a.net);
  const best = byNet.slice(0, 12), worst = byNet.slice(-12).reverse();
  const maxCell = Math.max(1, ...stocks.flatMap((s) => Object.values(s.by_system).map((v) => Math.abs(v.net))));
  const systems = data?.systems || [];
  const totalNet = traded.reduce((a, s) => a + s.net, 0);
  const winners = traded.filter((s) => s.net > 0).length;

  const columns = [
    { key: "symbol", label: "Stock", render: (s) => <b>{s.symbol}</b> },
    { key: "industry", label: "Industry", render: (s) => <span className="hint">{s.industry}</span> },
    { key: "trades", label: "Trades", align: "right" },
    { key: "win_rate", label: "Win %", align: "right", render: (s) => pct(s.win_rate) },
    { key: "net", label: "Net P&L", align: "right", render: (s) => (s.trades ? money(s.net) : "-") },
    { key: "costs", label: "Costs", align: "right", render: (s) => (s.trades ? fmt(s.costs) : "-") },
    { key: "best_system", label: "Best strategy", sort: (s) => (s.best_system ? s.by_system[s.best_system].net : null),
      render: (s) => (s.best_system ? <span className="sys-chip" title="the system that made the most in this stock">{short(s.best_system)}</span> : "-") },
    ...systems.map((sy) => ({
      key: `sys-${sy.key}`, label: short(sy.key), title: `${sy.name} (${sy.strategy_id}) - net P&L in this stock`, align: "right",
      sort: (s) => (s.by_system[sy.key].trades ? s.by_system[sy.key].net : null),
      render: (s) => <Heat v={s.by_system[sy.key].net} max={maxCell} trades={s.by_system[sy.key].trades} />,
    })),
    { key: "open", label: "Open", align: "right", sort: (s) => s.open_positions.length, render: (s) => (s.open_positions.length ? <span title={s.open_positions.map((p) => p.system_key).join(", ")}>{s.open_positions.length} <span className={`hint ${cls(s.open_unrealized)}`}>({sign(s.open_unrealized)})</span></span> : "-") },
  ];

  return (
    <section>
      <div className="controls" style={{ marginTop: 0 }}>
        <h2 style={{ margin: 0 }}>Stocks</h2>
        <div className="seg-group">
          {["paper", "live"].map((m) => <button key={m} className={`seg-btn ${mode === m ? "active" : ""}`} onClick={() => setMode(m)}>{m}</button>)}
        </div>
      </div>
      <p className="section-label">What every traded stock (NIFTY 50 plus the added ones) gave, which strategy traded it and how each one did - across all three systems. Click a stock for its full story.</p>
      {!data ? <p className="hint">loading...</p> : (
        <>
          <div className="kpi-grid" style={{ marginTop: 0 }}>
            <Kpi label="Stocks traded" value={traded.length} sub={`${winners} made money, ${traded.length - winners} lost`} />
            <Kpi label="Net P&L, all stocks" value={sign(totalNet)} tone={cls(totalNet)} />
            <Kpi label="Best stock" value={best[0] ? best[0].symbol : "-"} tone="pos" sub={best[0] ? sign(best[0].net) : ""} />
            <Kpi label="Worst stock" value={worst[0] ? worst[0].symbol : "-"} tone="neg" sub={worst[0] ? sign(worst[0].net) : ""} />
            <Kpi label="Best industry" value={data.industries[0]?.industry || "-"} sub={data.industries[0] ? sign(data.industries[0].net) : ""} />
          </div>
          <div className="chart-grid">
            <PnlBars title="Best 12 stocks" data={best} xKey="symbol" layout="vertical" height={Math.max(200, best.length * 26)} />
            <PnlBars title="Worst 12 stocks" data={worst} xKey="symbol" layout="vertical" height={Math.max(200, worst.length * 26)} />
            <PnlBars title="Net P&L by industry" hint="all systems together" data={data.industries} xKey="industry" layout="vertical" height={Math.max(260, data.industries.length * 32)} wide />
          </div>
          <div className="stock-filters">
            <input placeholder="search stock, company or industry" value={query} onChange={(e) => setQuery(e.target.value)} />
            <label className="hint"><input type="checkbox" style={{ minWidth: 0 }} checked={onlyTraded} onChange={(e) => setOnlyTraded(e.target.checked)} /> traded only</label>
            <label className="hint"><input type="checkbox" style={{ minWidth: 0 }} checked={onlyUniverse} onChange={(e) => setOnlyUniverse(e.target.checked)} /> NIFTY 50 only</label>
            <span className="hint">{shown.length} stocks - system columns show net P&L of that system in the stock</span>
          </div>
          <DataTable className="vault-table" rows={shown} rowKey={(s) => s.symbol} onRowClick={(s) => setSelected(s.symbol)} activeKey={selected}
                     pageSize={60} columns={columns} initialSort={{ key: "net", dir: "desc" }} empty="no stocks match" />
          {selected && <StockDetail symbol={selected} mode={mode} onOpenChart={(sym) => onSelectSymbol(sym, mode)} />}
        </>
      )}
    </section>
  );
}
