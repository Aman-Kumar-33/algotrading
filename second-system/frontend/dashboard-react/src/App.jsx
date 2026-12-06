import { Suspense, lazy, useEffect, useState } from "react";
import { api } from "./api.js";
import Overview from "./pages/Overview.jsx";
import { CircularGauge } from "./components/charts.jsx";

// Everything except the first page (Overview) is its own chunk, and all of them are fetched in the background right after the first paint,
// so the first screen is small and a tab / chart opens instantly instead of waiting for the download.
const loaders = {
  strategies: () => import("./pages/Strategies.jsx"),
  paper: () => import("./pages/TradingSession.jsx"),
  history: () => import("./pages/History.jsx"),
  stocks: () => import("./pages/Stocks.jsx"),
  backtesting: () => import("./pages/Backtesting.jsx"),
  modal: () => import("./components/StockDetailModal.jsx"),
};
const History = lazy(loaders.history);
const Strategies = lazy(loaders.strategies);
const Stocks = lazy(loaders.stocks);
const TradingSession = lazy(loaders.paper);
const Backtesting = lazy(loaders.backtesting);
const StockDetailModal = lazy(loaders.modal);

const TABS = [
  ["overview", "Overview"],
  ["history", "History"],
  ["strategies", "Strategy Vault"],
  ["stocks", "Stocks"],
  ["paper", "Paper Trading"],
  ["live", "Live Trading"],
  ["backtesting", "Backtesting"],
];

// Sys3 and Sys5 are separate servers on their own ports with their own database: their own Overview (paper only), trading page and
// history - and the same fleet-wide Strategy Vault and Stocks pages as the baseline.
const FOLLOWER_TABS = [
  ["overview", "Overview"],
  ["paper", "Paper Trading"],
  ["history", "History"],
  ["strategies", "Strategy Vault"],
  ["stocks", "Stocks"],
];

// Which system this page belongs to is remembered per browser origin (= per port = per system), so the very first paint already carries the
// right name and tab set instead of flashing a blank "Algo System" until /api/status answers.
const CACHE_KEY = "algo.instance";
function cachedInstance() {
  try { return JSON.parse(localStorage.getItem(CACHE_KEY) || "null"); } catch { return null; }
}
function cacheInstance(inst) {
  try { localStorage.setItem(CACHE_KEY, JSON.stringify({ name: inst.name, key: inst.key, label: inst.label, follows: !!inst.follows })); } catch { /* private mode */ }
}

export default function App() {
  const [tab, setTab] = useState("overview");
  const [config, setConfig] = useState(null);   // /api/status config: timeframe, limits, which system this is
  const inst = config?.instance || cachedInstance();
  const isFollower = !!inst?.follows;
  const tabs = isFollower ? FOLLOWER_TABS : TABS;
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
    api("/api/status").then((d) => { setConfig(d.config); if (d.config?.instance) cacheInstance(d.config.instance); }).catch(() => {});
    // warm every other page and the chart in the background once the first screen is up
    const t = setTimeout(() => Object.values(loaders).forEach((load) => load().catch(() => {})), 400);
    return () => clearTimeout(t);
  }, []);

  useEffect(() => {
    document.title = inst?.name ? `${inst.name} - Algo System` : "Algo System";
  }, [inst?.name]);

  useEffect(() => {
    let alive = true;
    const load = () => api("/api/overview").then((d) => alive && setOverview(d)).catch(() => {});
    load();
    const id = setInterval(load, 5000);
    return () => { alive = false; clearInterval(id); };
  }, []);

  const pageName = (tabs.find(([key]) => key === tab) || [])[1] || "";

  return (
    <>
      <header className={`topbar sys-${inst?.key || "none"}`}>
        <h1>Algo System</h1>
        {inst?.name && <span className="sys-badge" title="the system this window shows">{inst.label ? `${inst.label} · ` : ""}{inst.name}</span>}
        {marketStatus && <span className={`market-badge ${marketStatus.is_open ? "open" : "closed"}`}>{marketStatus.state}</span>}
      </header>
      <div className="shell">
        <aside className="sidebar">
          {tabs.map(([key, label]) => (
            <button key={key} className={`sidebar-btn ${tab === key ? "active" : ""}`} onClick={() => setTab(key)}>{label}</button>
          ))}
          {(inst?.links || config?.instance?.links || []).map((l) => (
            <a key={l.url} className="sidebar-btn" href={l.key ? `/open/${l.key}` : l.url} target="_blank" rel="noreferrer"
               style={{ textDecoration: "none", display: "block" }}>{l.name} &#8599;</a>
          ))}
          {overview && (
            <div className="sidebar-gauges">
              <CircularGauge label="Paper P&L" value={overview.paper.net_pnl} max={Math.max(Math.abs(overview.paper.net_pnl), overview.capital.paper_capital * 0.02, 1)} />
              {!isFollower && <CircularGauge label="Live P&L" value={overview.live.net_pnl} max={Math.max(Math.abs(overview.live.net_pnl), (overview.capital.capital || 1) * 0.02, 1)} />}
            </div>
          )}
        </aside>
        <main className="main-content">
          {inst?.name && <div className={`sys-strip sys-${inst.key || "none"}`}><b>{inst.name}</b><span>{pageName}</span></div>}
          <Suspense fallback={<p className="hint">loading...</p>}>
            {tab === "overview" && <Overview overview={overview} onSelectSymbol={onSelectSymbol} paperOnly={isFollower} />}
            {tab === "history" && <History onSelectSymbol={onSelectSymbol} />}
            {tab === "strategies" && <Strategies ownKey={inst?.key} />}
            {tab === "stocks" && <Stocks onSelectSymbol={onSelectSymbol} />}
            {tab === "paper" && <TradingSession mode="paper" marketStatus={marketStatus} onSelectSymbol={onSelectSymbol} />}
            {tab === "live" && !isFollower && <TradingSession mode="live" marketStatus={marketStatus} onSelectSymbol={onSelectSymbol} />}
            {tab === "backtesting" && <Backtesting />}
          </Suspense>
        </main>
      </div>
      {selected && (
        <Suspense fallback={null}>
          <StockDetailModal symbol={selected.symbol} mode={selected.mode} systemName={inst?.name} onClose={() => setSelected(null)} />
        </Suspense>
      )}
    </>
  );
}
