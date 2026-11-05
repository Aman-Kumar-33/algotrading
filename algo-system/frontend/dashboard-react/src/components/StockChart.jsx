import { useEffect, useRef } from "react";
import { createChart, CandlestickSeries, createSeriesMarkers, ColorType } from "lightweight-charts";
import { fmt } from "../api.js";

const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

// Timestamps from the backend are "YYYY-MM-DD HH:MM:SS+05:30" (IST) - lightweight-charts wants epoch
// seconds for an intraday series (business-day strings only work for daily bars).
function toUnixTime(ts) {
  return Math.floor(new Date(ts.replace(" ", "T")).getTime() / 1000);
}

// TradingView's own open-source charting engine (pan/zoom/crosshair built in) - not the paid Charting
// Library/widget, which can't be freely embedded with custom per-trade markers like this needs.
export default function StockChart({ candles, trades = [], height = 420 }) {
  const containerRef = useRef(null);
  const tooltipRef = useRef(null);
  const chartRef = useRef(null);

  useEffect(() => {
    if (!containerRef.current) return;
    const chart = createChart(containerRef.current, {
      height,
      layout: { background: { type: ColorType.Solid, color: cssVar("--panel") || "#0d0f12" },
               textColor: cssVar("--muted") || "#7d8694" },
      grid: { vertLines: { color: cssVar("--border") || "#1c1f24" }, horzLines: { color: cssVar("--border") || "#1c1f24" } },
      timeScale: { timeVisible: true, secondsVisible: false },
      crosshair: { mode: 0 },
    });
    const series = chart.addSeries(CandlestickSeries, {
      upColor: cssVar("--green") || "#2ecc71", downColor: cssVar("--red") || "#ff5c5c",
      borderVisible: false, wickUpColor: cssVar("--green") || "#2ecc71", wickDownColor: cssVar("--red") || "#ff5c5c",
    });
    chartRef.current = { chart, series };

    const onResize = () => chart.applyOptions({ width: containerRef.current.clientWidth });
    onResize();
    window.addEventListener("resize", onResize);
    return () => { window.removeEventListener("resize", onResize); chart.remove(); };
  }, [height]);

  useEffect(() => {
    const ref = chartRef.current;
    if (!ref || !candles || !candles.length) return;
    const bars = candles.map((c) => ({ time: toUnixTime(c.ts), open: c.open, high: c.high, low: c.low, close: c.close }));
    ref.series.setData(bars);

    const byTime = {};
    for (const c of candles) byTime[toUnixTime(c.ts)] = c;
    const nearestTime = (ts) => {
      const target = toUnixTime(ts);
      let best = bars[0]?.time ?? target;
      for (const b of bars) { if (b.time <= target) best = b.time; else break; }
      return best;
    };

    const markers = [];
    const details = {};   // time -> popup text, keyed by the marker's snapped bar time
    for (const t of trades) {
      if (t.entry_ts) {
        const time = nearestTime(t.entry_ts);
        markers.push({ time, position: "belowBar", color: cssVar("--accent") || "#4f8cff",
                      shape: t.side === "BUY" ? "arrowUp" : "arrowDown", text: "entry" });
        details[`entry-${time}`] = `${t.strategy_id} - ${t.side} entry @ ${fmt(t.entry_price, 2)}`;
      }
      if (t.exit_ts) {
        const time = nearestTime(t.exit_ts);
        const good = (t.pnl_net ?? 0) >= 0;
        markers.push({ time, position: "aboveBar", color: good ? (cssVar("--green") || "#2ecc71") : (cssVar("--red") || "#ff5c5c"),
                      shape: t.side === "BUY" ? "arrowDown" : "arrowUp", text: "exit" });
        details[`exit-${time}`] = `${t.strategy_id} - exit (${t.exit_reason}) @ ${fmt(t.exit_price, 2)} (${fmt(t.pnl_net, 0)})`;
      }
    }
    markers.sort((a, b) => a.time - b.time);
    const markersApi = createSeriesMarkers(ref.series, markers);

    const handleClick = (param) => {
      if (!tooltipRef.current) return;
      if (!param.time) { tooltipRef.current.style.display = "none"; return; }
      const hit = details[`exit-${param.time}`] || details[`entry-${param.time}`];
      if (!hit) { tooltipRef.current.style.display = "none"; return; }
      tooltipRef.current.textContent = hit;
      tooltipRef.current.style.display = "block";
      tooltipRef.current.style.left = `${param.point.x + 12}px`;
      tooltipRef.current.style.top = `${param.point.y + 12}px`;
    };
    ref.chart.subscribeClick(handleClick);
    ref.chart.timeScale().fitContent();
    return () => { ref.chart.unsubscribeClick(handleClick); markersApi.detach(); };
  }, [candles, trades]);

  return (
    <div className="chart-area" style={{ position: "relative" }}>
      <div ref={containerRef} />
      <div ref={tooltipRef} className="chart-tooltip" style={{ display: "none" }} />
      <div className="chart-legend">
        <span className="legend-item"><span className="dot" style={{ background: "var(--accent)" }} />entry</span>
        <span className="legend-item"><span className="dot" style={{ background: "var(--green)" }} />exit (profit)</span>
        <span className="legend-item"><span className="dot" style={{ background: "var(--red)" }} />exit (loss)</span>
        <span className="hint">click a marker for strategy/price details - drag to pan, scroll/pinch to zoom</span>
      </div>
    </div>
  );
}
