import { useEffect, useState } from "react";
import { api, fmt, pct, cls } from "../api.js";
import DataTable from "../components/DataTable.jsx";
import { COLORS, DrawdownChart, Donut, EquityChart, PnlBars, ReturnHistogram, Sparkline } from "../components/viz.jsx";

const sign = (v, d = 0) => (v == null ? "-" : `${v > 0 ? "+" : ""}${fmt(v, d)}`);
const pctv = (v, d = 1) => (v == null ? "-" : `${v.toFixed(d)}%`);
const dur = (min) => {
  if (min == null) return "-";
  if (min < 90) return `${min.toFixed(0)} min`;
  if (min < 60 * 36) return `${(min / 60).toFixed(1)} h`;
  return `${(min / 1440).toFixed(1)} days`;
};
const when = (ts) => (ts ? ts.slice(0, 16).replace("T", " ") : "-");

function Kpi({ label, value, sub, tone }) {
  return (
    <div className="kpi">
      <div className="k-label">{label}</div>
      <div className={`k-value ${tone || ""}`}>{value}</div>
      {sub && <div className="k-sub">{sub}</div>}
    </div>
  );
}

const money = (v) => <span className={cls(v)}>{sign(v)}</span>;

const VAULT_COLUMNS = [
  { key: "system", label: "System", render: (r) => <><span className={`run-dot ${r.running ? "on" : ""}`} title={r.running ? "trading process running" : "trading process not running"} />{r.system}</> },
  { key: "strategy_id", label: "Strategy", render: (r) => <span className="mono">{r.strategy_id}</span> },
  { key: "status", label: "Status", render: (r) => <span className={`badge-${r.status}`}>{r.status}</span> },
  { key: "feed_group", label: "Feed", title: "the shared Angel websocket this system's ticks come from", render: (r) => <span className="sys-chip">{r.feed_group || "own"}</span> },
  { key: "trades", label: "Trades", align: "right" },
  { key: "win_rate", label: "Win %", align: "right", render: (r) => pct(r.win_rate) },
  { key: "net", label: "Net P&L", align: "right", render: (r) => money(r.net) },
  { key: "net_pct", label: "Net % cap", align: "right", title: "net P&L as % of the system's paper capital", render: (r) => <span className={cls(r.net_pct)}>{pctv(r.net_pct, 2)}</span> },
  { key: "gross", label: "Gross", align: "right", render: (r) => money(r.gross) },
  { key: "costs", label: "Costs", align: "right", render: (r) => fmt(r.costs) },
  { key: "profit_factor", label: "PF", align: "right", title: "profit factor: gross wins / gross losses", render: (r) => fmt(r.profit_factor, 2) },
  { key: "expectancy", label: "Per trade", align: "right", title: "average net P&L per trade", render: (r) => money(r.expectancy) },
  { key: "max_drawdown", label: "Max DD", align: "right", render: (r) => <span className="neg">{fmt(r.max_drawdown)}</span> },
  { key: "today_net", label: "Today", align: "right", render: (r) => <>{money(r.today_net)} <span className="hint">({r.today_trades})</span></> },
  { key: "open_positions", label: "Open", align: "right", title: "open positions (unrealised P&L)", render: (r) => <>{r.open_positions} <span className={`hint ${cls(r.open_unrealized)}`}>({sign(r.open_unrealized)})</span></> },
  { key: "spark", label: "Trend", sort: (r) => r.net, render: (r) => <Sparkline values={r.spark} /> },
];

function Overview({ d }) {
  const s = d.summary, x = d.extra;
  const wl = [{ name: "winning trades", value: x.wins || 0, color: COLORS.green }, { name: "losing trades", value: x.losses || 0, color: COLORS.red }];
  const split = [
    { name: "kept as profit", value: Math.max(s.net_pnl, 0), color: COLORS.green },
    { name: "lost in trading", value: Math.max(-s.gross_pnl, 0), color: COLORS.red },
    { name: "paid as costs", value: s.total_costs, color: COLORS.yellow },
  ].map((r) => ({ ...r, value: Math.round(r.value) }));
  return (
    <>
      <div className="kpi-grid">
        <Kpi label="Net P&L" value={sign(s.net_pnl)} tone={cls(s.net_pnl)} sub={`${pctv((100 * s.net_pnl) / d.capital, 2)} of ${fmt(d.capital)}`} />
        <Kpi label="Gross P&L" value={sign(s.gross_pnl)} tone={cls(s.gross_pnl)} sub="before costs" />
        <Kpi label="Costs paid" value={fmt(s.total_costs)} sub={`${pctv(x.cost_pct_of_turnover, 3)} of turnover - ${fmt(x.avg_cost_per_trade)} / trade`} />
        <Kpi label="Trades" value={s.trades} sub={`${x.wins} won / ${x.losses} lost`} />
        <Kpi label="Win rate" value={pct(s.win_rate)} sub={`best streak ${x.max_win_streak} / worst ${x.max_loss_streak}`} />
        <Kpi label="Profit factor" value={fmt(s.profit_factor, 2)} sub="gross wins / gross losses" />
        <Kpi label="Expectancy" value={sign(s.expectancy)} tone={cls(s.expectancy)} sub="net per trade" />
        <Kpi label="Avg win / loss" value={`${fmt(x.avg_win)} / ${fmt(x.avg_loss)}`} sub={`payoff ratio ${fmt(x.payoff_ratio, 2)}`} />
        <Kpi label="Best / worst trade" value={`${fmt(x.best_trade)} / ${fmt(x.worst_trade)}`} />
        <Kpi label="Max drawdown" value={fmt(s.max_drawdown)} tone="neg" sub="on the net equity curve" />
        <Kpi label="Sharpe / Sortino" value={`${fmt(s.sharpe, 2)} / ${fmt(s.sortino, 2)}`} sub="annualised, daily" />
        <Kpi label="Avg return / trade" value={pctv(x.avg_return_pct, 2)} sub={`median ${pctv(x.median_return_pct, 2)}`} />
        <Kpi label="Avg trade size" value={fmt(x.avg_invested)} sub={`total invested ${fmt(x.total_invested)}`} />
        <Kpi label="Avg holding" value={dur(x.avg_held_minutes)} sub={`${x.overnight_trades} held overnight`} />
        <Kpi label="Stocks traded" value={x.stocks_traded} />
        <Kpi label="Avg R" value={x.avg_r == null ? "-" : x.avg_r.toFixed(2)} sub="result / initial risk" />
      </div>
      <div className="chart-grid">
        <EquityChart data={d.equity} />
        <DrawdownChart data={d.equity} />
        <PnlBars title="P&L of each trade" hint="every closed trade, in order" data={d.equity} xKey="n" yKey="trade" valueName="net P&L" tickEvery={Math.ceil(d.equity.length / 14) || 1} />
        <PnlBars title="Net P&L per day" hint="by the day the trade was closed" data={d.daily} xKey="day" formatX={(v) => v.slice(5)} />
        <ReturnHistogram data={d.hist} />
        <Donut title="Winners vs losers" data={wl} />
        <Donut title="Where the money went" hint="profit kept, trading losses, and costs paid" data={split} />
        <PnlBars title="Net P&L by entry hour" hint="the hour the position was opened (IST)" data={d.by_hour} xKey="hour" />
        <PnlBars title="Net P&L by weekday" data={d.by_weekday} xKey="weekday" />
        <PnlBars title="Net P&L by exit reason" hint="why the position was closed" data={d.by_exit} xKey="exit_reason" />
      </div>
    </>
  );
}

function StocksTab({ d }) {
  const rows = d.by_symbol;
  const top = [...rows].sort((a, b) => b.net - a.net);
  const best = top.slice(0, 10), worst = top.slice(-10).reverse();
  return (
    <>
      <div className="chart-grid">
        <PnlBars title="Best 10 stocks (net P&L)" data={best} xKey="symbol" yKey="net" layout="vertical" height={Math.max(180, best.length * 28)} />
        <PnlBars title="Worst 10 stocks (net P&L)" data={worst} xKey="symbol" yKey="net" layout="vertical" height={Math.max(180, worst.length * 28)} />
      </div>
      <p className="section-label">Every stock this strategy traded</p>
      <DataTable rows={rows} rowKey={(r) => r.symbol} pageSize={30} initialSort={{ key: "net", dir: "desc" }} columns={[
        { key: "symbol", label: "Stock" }, { key: "trades", label: "Trades", align: "right" },
        { key: "win_rate", label: "Win %", align: "right", render: (r) => pct(r.win_rate) },
        { key: "gross", label: "Gross", align: "right", render: (r) => money(r.gross) },
        { key: "costs", label: "Costs", align: "right", render: (r) => fmt(r.costs) },
        { key: "net", label: "Net P&L", align: "right", render: (r) => money(r.net) },
        { key: "avg_return_pct", label: "Avg return", align: "right", render: (r) => <span className={cls(r.avg_return_pct)}>{pctv(r.avg_return_pct, 2)}</span> },
        { key: "best", label: "Best", align: "right", render: (r) => fmt(r.best) },
        { key: "worst", label: "Worst", align: "right", render: (r) => fmt(r.worst) },
      ]} />
    </>
  );
}

function TradesTab({ d }) {
  return (
    <>
      {d.open_positions.length > 0 && (
        <>
          <p className="section-label">Open positions now</p>
          <DataTable rows={d.open_positions} rowKey={(r) => r.symbol + r.opened_at} columns={[
            { key: "symbol", label: "Stock" }, { key: "qty", label: "Qty", align: "right" },
            { key: "entry_price", label: "Entry", align: "right", render: (r) => fmt(r.entry_price, 2) },
            { key: "ltp", label: "Last", align: "right", render: (r) => fmt(r.ltp, 2) },
            { key: "invested", label: "Invested", align: "right", render: (r) => fmt(r.invested) },
            { key: "unrealized", label: "Unrealised", align: "right", render: (r) => money(r.unrealized) },
            { key: "unrealized_pct", label: "%", align: "right", render: (r) => <span className={cls(r.unrealized_pct)}>{pctv(r.unrealized_pct, 2)}</span> },
            { key: "opened_at", label: "Opened", render: (r) => when(r.opened_at) },
          ]} />
        </>
      )}
      <p className="section-label" style={{ marginTop: 18 }}>Closed trades (newest first, last {d.trades.length})</p>
      <DataTable rows={d.trades} rowKey={(r, i) => i} pageSize={30} columns={[
        { key: "symbol", label: "Stock" }, { key: "side", label: "Side" }, { key: "qty", label: "Qty", align: "right" },
        { key: "entry_ts", label: "Bought", render: (r) => <>{when(r.entry_ts)} @ {fmt(r.entry_price, 2)}</> },
        { key: "exit_ts", label: "Sold", render: (r) => <>{when(r.exit_ts)} @ {fmt(r.exit_price, 2)}</> },
        { key: "held_minutes", label: "Held", align: "right", render: (r) => dur(r.held_minutes) },
        { key: "exit_reason", label: "Exit" },
        { key: "invested", label: "Invested", align: "right", render: (r) => fmt(r.invested) },
        { key: "gross", label: "Gross", align: "right", render: (r) => money(r.gross) },
        { key: "costs", label: "Costs", align: "right", render: (r) => fmt(r.costs) },
        { key: "net", label: "Net", align: "right", render: (r) => money(r.net) },
        { key: "return_pct", label: "Return", align: "right", render: (r) => <span className={cls(r.return_pct)}>{pctv(r.return_pct, 2)}</span> },
        { key: "r", label: "R", align: "right", render: (r) => (r.r == null ? "-" : r.r.toFixed(2)) },
      ]} />
    </>
  );
}

function SignalsTab({ d }) {
  const sg = d.signals;
  const status = sg.by_status.map((r) => ({ name: r.status.toLowerCase(), value: r.n, color: r.status === "ACCEPTED" ? COLORS.green : r.status === "REJECTED" ? COLORS.red : COLORS.muted }));
  return (
    <>
      <div className="chart-grid">
        <Donut title="What happened to the signals" hint={`${sg.total} signals generated by this system`} data={status} />
        <PnlBars title="Why signals were not traded" hint="count by reason" data={sg.reject_reasons} xKey="reason" yKey="n" layout="vertical" valueName="signals"
                 height={Math.max(200, sg.reject_reasons.length * 30)} />
      </div>
      <p className="section-label">Latest signals</p>
      <DataTable rows={sg.recent} rowKey={(r, i) => i} pageSize={20} columns={[
        { key: "ts", label: "When", render: (r) => when(r.ts) }, { key: "symbol", label: "Stock" }, { key: "side", label: "Side" },
        { key: "entry", label: "Price", align: "right", render: (r) => fmt(r.entry, 2) },
        { key: "status", label: "Status", render: (r) => <span className={r.status === "ACCEPTED" ? "pos" : "neg"}>{r.status}</span> },
        { key: "reject_reason", label: "Reason not traded", render: (r) => r.reject_reason || "-" },
        { key: "reason", label: "Signal" },
      ]} />
    </>
  );
}

function ConfigTab({ d }) {
  const bt = d.backtest;
  return (
    <div className="chart-grid">
      <div className="chart-card">
        <div className="chart-card-title">How this system is set up</div>
        <table className="kv-table"><tbody>
          {d.config.map((r) => <tr key={r.label}><td>{r.label}</td><td>{String(r.value)}</td></tr>)}
        </tbody></table>
      </div>
      <div className="chart-card">
        <div className="chart-card-title">Backtest (on disk)</div>
        {bt ? (
          <table className="kv-table"><tbody>
            {[["Trades", bt.trades], ["Win rate", pct(bt.win_rate)], ["Gross P&L", fmt(bt.gross_pnl)], ["Costs", fmt(bt.total_costs)],
              ["Net P&L", fmt(bt.net_pnl)], ["Profit factor", fmt(bt.profit_factor, 2)], ["Max drawdown", fmt(bt.max_drawdown)], ["Sharpe", fmt(bt.sharpe, 2)]]
              .map(([k, v]) => <tr key={k}><td>{k}</td><td>{v}</td></tr>)}
          </tbody></table>
        ) : <p className="hint">No backtest result is stored for this strategy.</p>}
        {d.regimes.length > 0 && (
          <>
            <div className="chart-card-title" style={{ marginTop: 14 }}>Ensemble tracker (per market regime)</div>
            <table className="kv-table"><tbody>
              {d.regimes.map((r) => <tr key={r.regime}><td>{r.regime}</td><td>n={r.n}, mean R {fmt(r.mean_r, 3)}</td></tr>)}
            </tbody></table>
          </>
        )}
      </div>
    </div>
  );
}

const TABS = [["overview", "Performance"], ["stocks", "Stocks"], ["trades", "Trades"], ["signals", "Signals"], ["config", "Setup"]];

function Inspector({ keyName, mode }) {
  const [d, setD] = useState(null);
  const [err, setErr] = useState(null);
  const [tab, setTab] = useState("overview");

  useEffect(() => {
    let alive = true;
    setD(null);
    setErr(null);
    const load = () => api(`/api/vault/strategy?key=${encodeURIComponent(keyName)}&mode=${mode}`)
      .then((r) => alive && setD(r)).catch((e) => alive && setErr(e.message));
    load();
    const id = setInterval(load, 15000);
    return () => { alive = false; clearInterval(id); };
  }, [keyName, mode]);

  if (err) return <p className="hint">could not load: {err}</p>;
  if (!d) return <p className="hint">loading...</p>;
  const noTrades = d.summary.trades === 0;
  return (
    <div className="inspector">
      <div className="inspector-head">
        <h2>{d.system}</h2><span className="pill accent mono">{d.strategy_id}</span>
        <span className="pill">{mode}</span>
        {!noTrades && <span className="hint">{when(d.extra.first_trade)} to {when(d.extra.last_trade)}</span>}
      </div>
      <p className="desc">{d.description}</p>
      <div className="tab-row">
        {TABS.map(([k, label]) => <button key={k} className={`tab-btn ${tab === k ? "active" : ""}`} onClick={() => setTab(k)}>{label}</button>)}
      </div>
      {tab === "overview" && (noTrades ? <p className="hint">This strategy has not closed a trade yet{d.open_positions.length ? ` - it has ${d.open_positions.length} open position(s), see the Trades tab` : ""}.</p> : <Overview d={d} />)}
      {tab === "stocks" && (noTrades ? <p className="hint">No closed trades yet.</p> : <StocksTab d={d} />)}
      {tab === "trades" && <TradesTab d={d} />}
      {tab === "signals" && <SignalsTab d={d} />}
      {tab === "config" && <ConfigTab d={d} />}
    </div>
  );
}

export default function Strategies({ ownKey }) {
  const [rows, setRows] = useState([]);
  const [mode, setMode] = useState("paper");
  const [selected, setSelected] = useState(ownKey || null);

  useEffect(() => {
    let alive = true;
    const load = () => api(`/api/vault?mode=${mode}`).then((d) => alive && setRows(d)).catch(() => {});
    load();
    const id = setInterval(load, 8000);
    return () => { alive = false; clearInterval(id); };
  }, [mode]);

  const totals = rows.reduce((a, r) => ({ net: a.net + r.net, costs: a.costs + r.costs, trades: a.trades + r.trades, open: a.open + r.open_positions }), { net: 0, costs: 0, trades: 0, open: 0 });
  return (
    <section>
      <div className="controls" style={{ marginTop: 0 }}>
        <h2 style={{ margin: 0 }}>Strategy Vault</h2>
        <div className="seg-group">
          {["paper", "live"].map((m) => <button key={m} className={`seg-btn ${mode === m ? "active" : ""}`} onClick={() => setMode(m)}>{m}</button>)}
        </div>
      </div>
      <p className="section-label">All three systems side by side - the same table on every dashboard. Click a row for everything about that strategy.</p>
      <div className="kpi-grid" style={{ marginTop: 0 }}>
        <Kpi label="Fleet net P&L" value={sign(totals.net)} tone={cls(totals.net)} />
        <Kpi label="Fleet costs" value={fmt(totals.costs)} />
        <Kpi label="Closed trades" value={totals.trades} />
        <Kpi label="Open positions" value={totals.open} />
      </div>
      <DataTable className="vault-table" rows={rows} rowKey={(r) => r.key} onRowClick={(r) => setSelected(r.key)} activeKey={selected}
                 pageSize={20} columns={VAULT_COLUMNS} empty="loading the systems..." />
      {selected && <Inspector keyName={selected} mode={mode} />}
    </section>
  );
}
