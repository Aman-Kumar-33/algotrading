import { useEffect, useState } from "react";
import { api } from "./api.js";
import Overview from "./pages/Overview.jsx";
import Strategies from "./pages/Strategies.jsx";
import TradingSession from "./pages/TradingSession.jsx";
import Backtesting from "./pages/Backtesting.jsx";
import History from "./pages/History.jsx";
import Logs from "./pages/Logs.jsx";
import { CircularGauge } from "./components/charts.jsx";
import StockDetailModal from "./components/StockDetailModal.jsx";

const TABS = [
  ["overview", "Overview"],
  ["history", "History"],
  ["strategies", "Strategy Vault"],
  ["paper", "Paper Trading"],
  ["live", "Live Trading"],
  ["backtesting", "Backtesting"],
  ["logs", "Logs"],
];

export default function App() {
  const [tab, setTab] = useState("overview");
  const [marketStatus, setMarketStatus] = useState(null);
  const [overview, setOverview] = useState(null);
  const [selected, setSelected] = useState(null);   // { symbol, mode } | null
  const onSelectSymbol = (symbol, selMode = "paper") => setSelected(symbol ? { symbol, mode: selMode } : null);

  useEffect(() => {
    let alive = true;
    const load = () => api("/api/market_status").then((d) => alive && setMarketStatus(d)).catch(() => {});
    load();
    const id = setInterval(load, 15000);
    return () => { alive = false; clearInterval(id); };
  }, []);

  useEffect(() => {
    let alive = true;
    const load = () => api("/api/overview").then((d) => alive && setOverview(d)).catch(() => {});
    load();
    const id = setInterval(load, 5000);
    return () => { alive = false; clearInterval(id); };
  }, []);

  return (
    <>
      <header className="topbar">
        <h1>Algo System</h1>
        {marketStatus && <span className={`market-badge ${marketStatus.is_open ? "open" : "closed"}`}>{marketStatus.state}</span>}
      </header>
      <div className="shell">
        <aside className="sidebar">
          {TABS.map(([key, label]) => (
            <button key={key} className={`sidebar-btn ${tab === key ? "active" : ""}`} onClick={() => setTab(key)}>{label}</button>
          ))}
          {overview && (
            <div className="sidebar-gauges">
              <CircularGauge label="Paper P&L" value={overview.paper.net_pnl} max={Math.max(Math.abs(overview.paper.net_pnl), overview.capital.paper_capital * 0.02, 1)} />
              <CircularGauge label="Live P&L" value={overview.live.net_pnl} max={Math.max(Math.abs(overview.live.net_pnl), (overview.capital.capital || 1) * 0.02, 1)} />
            </div>
          )}
        </aside>
        <main className="main-content">
          {tab === "overview" && <Overview overview={overview} onSelectSymbol={onSelectSymbol} />}
          {tab === "history" && <History onSelectSymbol={onSelectSymbol} />}
          {tab === "strategies" && <Strategies />}
          {tab === "paper" && <TradingSession mode="paper" marketStatus={marketStatus} onSelectSymbol={onSelectSymbol} />}
          {tab === "live" && <TradingSession mode="live" marketStatus={marketStatus} onSelectSymbol={onSelectSymbol} />}
          {tab === "backtesting" && <Backtesting />}
          {tab === "logs" && <Logs />}
        </main>
      </div>
      <StockDetailModal symbol={selected?.symbol} mode={selected?.mode} onClose={() => setSelected(null)} />
    </>
  );
}
