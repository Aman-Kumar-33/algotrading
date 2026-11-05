import { fmt, cls } from "../api.js";

export function PositionsTable({ positions, onSelect }) {
  return (
    <table>
      <thead><tr><th>Symbol</th><th>Side</th><th>Qty</th><th>Entry</th><th>LTP</th><th>Unrealized P&L</th>
        <th>Stop</th><th>Product</th><th>Carried</th></tr></thead>
      <tbody>
        {positions.map((p, i) => (
          <tr key={i} className={onSelect ? "clickable-row" : ""} onClick={() => onSelect?.(p.symbol)}>
            <td>{p.symbol}</td><td>{p.side}</td><td>{p.qty}</td><td>{fmt(p.entry_price, 2)}</td>
            <td>{p.ltp != null ? fmt(p.ltp, 2) : "-"}</td>
            <td className={cls(p.unrealized_pnl)}>{p.unrealized_pnl != null ? fmt(p.unrealized_pnl) : "-"}</td>
            <td>{fmt(p.stop_loss, 2)}</td><td>{p.product}</td><td>{p.carried ? "yes" : ""}</td></tr>
        ))}
        {positions.length === 0 && <tr><td colSpan="9" className="hint">no open positions</td></tr>}
      </tbody>
    </table>
  );
}

export function TradesTable({ trades, onSelect }) {
  return (
    <table>
      <thead><tr><th>Symbol</th><th>Strategy</th><th>Side</th><th>Entry</th><th>Exit</th>
        <th>Qty</th><th>Reason</th><th>Net P&L</th></tr></thead>
      <tbody>
        {trades.map((t, i) => (
          <tr key={i} className={onSelect ? "clickable-row" : ""} onClick={() => onSelect?.(t.symbol)}>
            <td>{t.symbol}</td><td>{t.strategy_id}</td><td>{t.side}</td>
            <td>{(t.entry_ts || "").slice(11, 19)}</td><td>{(t.exit_ts || "").slice(11, 19)}</td>
            <td>{t.qty}</td><td>{t.exit_reason}</td>
            <td className={cls(t.pnl_net)}>{fmt(t.pnl_net)}</td></tr>
        ))}
        {trades.length === 0 && <tr><td colSpan="8" className="hint">no trades yet today</td></tr>}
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
