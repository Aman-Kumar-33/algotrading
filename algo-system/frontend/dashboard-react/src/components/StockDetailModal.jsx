import { useEffect, useState } from "react";
import { api } from "../api.js";
import StockChart from "./StockChart.jsx";

const TIMEFRAMES = ["1m", "5m", "15m", "1h", "1d"];

export default function StockDetailModal({ symbol, mode = "paper", onClose }) {
  const [timeframe, setTimeframe] = useState("5m");
  const [data, setData] = useState(null);
  const [openPosition, setOpenPosition] = useState(null);
  const [exiting, setExiting] = useState(false);
  const [exitMsg, setExitMsg] = useState(null);

  useEffect(() => {
    if (!symbol) return;
    let alive = true;
    api(`/api/candles?symbol=${encodeURIComponent(symbol)}&timeframe=${timeframe}&mode=${mode}&limit=1500`)
      .then((d) => alive && setData(d)).catch(() => alive && setData({ candles: [], trades: [] }));
    return () => { alive = false; };
  }, [symbol, timeframe, mode]);

  useEffect(() => {
    if (!symbol) return;
    let alive = true;
    setExitMsg(null);
    api(`/api/positions?mode=${mode}`)
      .then((rows) => alive && setOpenPosition((rows || []).find((p) => p.symbol === symbol) || null))
      .catch(() => alive && setOpenPosition(null));
    return () => { alive = false; };
  }, [symbol, mode]);

  if (!symbol) return null;

  async function forceExit() {
    if (!window.confirm(`Force exit the open ${symbol} position now at market? This cannot be undone.`)) return;
    setExiting(true);
    setExitMsg(null);
    try {
      await api(`/api/positions/${encodeURIComponent(symbol)}/close`, { mode });
      setExitMsg("sell order queued - confirming fill...");
      for (let i = 0; i < 10; i++) {
        await new Promise((r) => setTimeout(r, 1500));
        const rows = await api(`/api/positions?mode=${mode}`).catch(() => null);
        if (rows && !rows.find((p) => p.symbol === symbol)) {
          setOpenPosition(null);
          const trades = await api(`/api/candles?symbol=${encodeURIComponent(symbol)}&timeframe=${timeframe}&mode=${mode}&limit=1500`).catch(() => null);
          if (trades) setData(trades);
          const last = trades?.trades?.[trades.trades.length - 1];
          setExitMsg(last ? `sold @ ${last.exit_price} - net P&L ${last.pnl_net?.toFixed(0)}` : "position closed");
          return;
        }
      }
      setExitMsg("still open - the trading process hasn't confirmed the sale yet, check back shortly");
    } catch (e) {
      setExitMsg(`failed: ${e.message}`);
    } finally {
      setExiting(false);
    }
  }

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-panel" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <h2>{symbol}</h2>
          <div className="seg-group">
            {TIMEFRAMES.map((tf) => (
              <button key={tf} className={`seg-btn ${timeframe === tf ? "active" : ""}`} onClick={() => setTimeframe(tf)}>{tf}</button>
            ))}
          </div>
          {openPosition && (
            <button className="danger" disabled={exiting} onClick={forceExit}>
              {exiting ? "exiting..." : "force exit"}
            </button>
          )}
          <button className="ghost" onClick={onClose}>close</button>
        </div>
        {exitMsg && <p className="hint">{exitMsg}</p>}
        {!data && <p className="hint">loading...</p>}
        {data && <StockChart candles={data.candles} trades={data.trades} />}
        {data && data.trades && data.trades.length > 0 && (
          <table>
            <thead><tr><th>Strategy</th><th>Side</th><th>Entry</th><th>Exit</th><th>Reason</th><th>Net P&L</th></tr></thead>
            <tbody>
              {data.trades.map((t, i) => (
                <tr key={i}><td>{t.strategy_id}</td><td>{t.side}</td>
                  <td>{t.entry_ts} @ {t.entry_price}</td><td>{t.exit_ts} @ {t.exit_price}</td>
                  <td>{t.exit_reason}</td><td className={t.pnl_net >= 0 ? "pos" : "neg"}>{t.pnl_net?.toFixed(0)}</td></tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
