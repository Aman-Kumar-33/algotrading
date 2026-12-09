import { fmt, cls } from "../api.js";

// "2026-11-17T09:44:57+05:30" -> "2026-11-17 09:44:57"
const stamp = (ts) => (ts ? String(ts).slice(0, 19).replace("T", " ") : "");
// 1.234 -> "+1.23%"
const pctText = (v) => (v == null ? "-" : `${v > 0 ? "+" : ""}${Number(v).toFixed(2)}%`);

export function PositionsTable({ positions, onSelect, onForceExit }) {
  return (
    <table>
      <thead><tr><th>Symbol</th><th>Strategy</th><th>Side</th><th>Bought at (date, time)</th><th>Qty bought</th><th>Buy price</th>
        <th>Invested</th><th>LTP</th><th>Unrealized P&L</th><th>Return</th><th>Stop</th><th>Held</th>{onForceExit && <th></th>}</tr></thead>
      <tbody>
        {positions.map((p, i) => (
          <tr key={i} className={onSelect ? "clickable-row" : ""} onClick={() => onSelect?.(p.symbol)}>
            <td>{p.symbol}</td><td>{p.strategy_id}</td><td>{p.side}</td>
            <td className="mono">{stamp(p.opened_at)}</td>
            <td>{fmt(p.qty)}</td><td>{fmt(p.entry_price, 2)}</td>
            <td>{fmt(p.invested ?? p.entry_price * p.qty)}</td>
            <td>{p.ltp != null ? fmt(p.ltp, 2) : "-"}</td>
            <td className={cls(p.unrealized_pnl)}>{p.unrealized_pnl != null ? fmt(p.unrealized_pnl) : "-"}</td>
            <td className={cls(p.unrealized_pct)}>{pctText(p.unrealized_pct)}</td>
            <td>{fmt(p.stop_loss, 2)}</td>
            <td>{p.held_days == null ? "" : p.held_days === 0 ? "today" : `${p.held_days} day${p.held_days === 1 ? "" : "s"}`}</td>
            {onForceExit && (
              <td><button className="danger" onClick={(e) => { e.stopPropagation(); onForceExit(p.symbol); }}>force exit</button></td>
            )}</tr>
        ))}
        {positions.length === 0 && <tr><td colSpan={onForceExit ? 13 : 12} className="hint">no open positions</td></tr>}
      </tbody>
    </table>
  );
}

// Finished trades (bought and sold). Return = net P&L (after all charges) as a % of the money put in (buy price x qty).
export function TradesTable({ trades, onSelect }) {
  return (
    <table>
      <thead><tr><th>Symbol</th><th>Strategy</th><th>Side</th><th>Bought (date, time)</th><th>Sold (date, time)</th>
        <th>Qty</th><th>Buy price</th><th>Sell price</th><th>Invested</th><th>Got back</th><th>Reason</th>
        <th title="the price move only: (sell price - buy price) x qty, before any charge">P&L before costs</th>
        <th title="STT + brokerage + exchange/SEBI fees + GST + stamp duty + DP charge">Txn cost</th><th>Net P&L</th>
        <th title="net P&L / invested">Profit / loss %</th></tr></thead>
      <tbody>
        {trades.map((t, i) => {
          const invested = t.invested ?? (t.entry_price || 0) * (t.qty || 0);
          const ret = t.return_pct ?? (invested ? (100 * (t.pnl_net || 0)) / invested : null);
          return (
            <tr key={i} className={onSelect ? "clickable-row" : ""} onClick={() => onSelect?.(t.symbol)}>
              <td>{t.symbol}</td><td>{t.strategy_id}</td><td>{t.side}</td>
              <td className="mono">{stamp(t.entry_ts)}</td><td className="mono">{stamp(t.exit_ts)}</td>
              <td>{fmt(t.qty)}</td><td>{fmt(t.entry_price, 2)}</td><td>{fmt(t.exit_price, 2)}</td>
              <td>{fmt(invested)}</td><td>{fmt(t.proceeds ?? (t.exit_price || 0) * (t.qty || 0))}</td>
              <td>{t.exit_reason}</td>
              <td className={cls(t.pnl_gross)}>{fmt(t.pnl_gross)}</td>
              <td className="neg">{fmt(t.costs)}</td>
              <td className={cls(t.pnl_net)}>{fmt(t.pnl_net)}</td>
              <td className={cls(ret)}><b>{pctText(ret)}</b></td></tr>
          );
        })}
        {trades.length === 0 && <tr><td colSpan="15" className="hint">no completed trades yet today</td></tr>}
        {trades.length > 0 && (
          <tr style={{ fontWeight: 600 }}>
            <td colSpan="8">Total ({trades.length} trades)</td>
            <td>{fmt(trades.reduce((a, t) => a + (t.invested ?? (t.entry_price || 0) * (t.qty || 0)), 0))}</td>
            <td></td><td></td>
            <td className={cls(trades.reduce((a, t) => a + (t.pnl_gross || 0), 0))}>{fmt(trades.reduce((a, t) => a + (t.pnl_gross || 0), 0))}</td>
            <td className="neg">{fmt(trades.reduce((a, t) => a + (t.costs || 0), 0))}</td>
            <td className={cls(trades.reduce((a, t) => a + (t.pnl_net || 0), 0))}>{fmt(trades.reduce((a, t) => a + (t.pnl_net || 0), 0))}</td>
            <td></td></tr>
        )}
      </tbody>
    </table>
  );
}

export function StrategyStatusStrip({ rows, weights }) {
  const promoted = rows.filter((r) => r.status === "PAPER" || r.status === "LIVE");
  return (
    <div className="flow-nodes" style={{ marginBottom: 16 }}>
      {promoted.map((r) => {
        const w = weights[r.id] || {};
        const maxW = Math.max(0, ...Object.values(w).map((v) => v.weight ?? 0));
        const muted = maxW <= 0.05;
        return (
          <div key={r.id} className={`flow-node ${muted ? "" : "pulse-good"}`} title={`max weight ${maxW.toFixed(2)}`}>
            {r.id} - {muted ? "muted" : "active"}
          </div>
        );
      })}
    </div>
  );
}
